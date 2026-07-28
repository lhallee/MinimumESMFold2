"""Readable Hugging Face-compatible ESMFold2-Fast model.

Quickstart::

    from minimum_esmfold2 import ESMFold2Model

    model = ESMFold2Model.from_pretrained(
        "biohub/ESMFold2-Fast",
        esmc_device="cuda",
        esmc_precision="fp8",
    ).eval()
    open("ubq.pdb", "w").write(model.infer_protein_as_pdb("MQIFVKTLTGKT..."))

This package intentionally implements only the released protein-only,
single-sequence path used by ``biohub/ESMFold2-Fast``.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from transformers.modeling_utils import PreTrainedModel

from .configs import ESMFold2Config
from .constants import (
    CHAR_VOCAB_SIZE,
    CONFIDENCE_EPS,
    MAX_ATOMIC_NUMBER,
    NONPOLYMER_ID,
    NUM_RES_TYPES,
)
from .esmc import (
    convert_te_modules_to_fp8_inplace,
    lm_precision_context,
    validate_esmc_fp8_runtime,
)
from .blocks import (
    DiffusionStructureHead,
    FoldingTrunk,
    InputsEmbedder,
    LanguageModelShim,
    ResIdxAsymIdSymIdEntityIdEncoding,
    RowAttentionPooling,
    compute_lm_hidden_states,
)
from .utils import (
    _categorical_mean,
    _compute_intra_token_idx,
    gather_rep_atom_coords,
    gather_token_to_atom,
)


class ConfidenceHead(nn.Module):
    """Predicts pLDDT, PAE, PDE, resolved-atom probability and distogram bins."""

    boundaries: Tensor

    def __init__(self, config: "ESMFold2Config") -> None:
        super().__init__()
        confidence_config = config.confidence_head
        d_single = config.d_single
        d_pair = config.d_pair
        d_inputs = config.inputs.d_inputs

        boundaries = torch.linspace(
            confidence_config.min_dist,
            confidence_config.max_dist,
            confidence_config.distogram_bins - 1,
        )  # (n_distogram_bins - 1,)
        self.register_buffer("boundaries", boundaries)
        self.dist_bin_pairwise_embed = nn.Embedding(
            confidence_config.distogram_bins, d_pair
        )

        self.s_norm = nn.LayerNorm(d_single)
        self.s_inputs_to_single = nn.Linear(d_inputs, d_single, bias=False)
        self.s_to_z = nn.Linear(d_inputs, d_pair, bias=False)
        self.s_to_z_transpose = nn.Linear(d_inputs, d_pair, bias=False)
        self.s_to_z_prod_in1 = nn.Linear(d_inputs, d_pair, bias=False)
        self.s_to_z_prod_in2 = nn.Linear(d_inputs, d_pair, bias=False)
        self.s_to_z_prod_out = nn.Linear(d_pair, d_pair, bias=False)
        self.s_input_to_s = nn.Linear(d_inputs, d_single, bias=False)
        self.s_inputs_norm = nn.LayerNorm(d_inputs)
        self.z_norm = nn.LayerNorm(d_pair)

        self.row_attention_pooling = RowAttentionPooling(
            d_pair=d_pair, d_single=d_single
        )

        trunk_config = confidence_config.folding_trunk
        self.folding_trunk = FoldingTrunk(
            n_layers=trunk_config.n_layers, d_pair=d_pair, expansion_ratio=4
        )

        self.plddt_ln = nn.LayerNorm(d_single)
        max_atoms_per_token = 23
        self.plddt_weight = nn.Parameter(
            torch.zeros(
                max_atoms_per_token,
                d_single,
                confidence_config.num_plddt_bins,
            )
        )

        self.pae_ln = nn.LayerNorm(d_pair)
        self.pae_head = nn.Linear(
            d_pair, confidence_config.num_pae_bins, bias=False
        )

        self.pde_ln = nn.LayerNorm(d_pair)
        self.pde_head = nn.Linear(
            d_pair, confidence_config.num_pde_bins, bias=False
        )

        self.resolved_ln = nn.LayerNorm(d_single)
        self.resolved_weight = nn.Parameter(
            torch.zeros(max_atoms_per_token, d_single, 2)
        )

    def set_kernel_backend(self, backend: str | None) -> None:
        self.folding_trunk.set_kernel_backend(backend)

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self.folding_trunk.set_chunk_size(chunk_size)

    @staticmethod
    def _repeat_batch(x: Tensor, num_diffusion_samples: int) -> Tensor:
        """Expand ``(b, ...)`` to ``(b * m, ...)`` over diffusion samples."""
        return (
            x
            if num_diffusion_samples == 1
            else x.repeat_interleave(num_diffusion_samples, 0)
        )

    @staticmethod
    def _flatten_sample_axis(x: Tensor) -> Tensor:
        """Flatten coordinates from ``(b, m, a, 3)`` to ``(b * m, a, 3)``."""
        if x.ndim == 4:
            batch_size, sample_count, atom_count, coordinate_dim = x.shape
            return x.reshape(
                batch_size * sample_count, atom_count, coordinate_dim
            )
        return x

    def forward(
        self,
        s_inputs: Tensor,
        z: Tensor,
        x_pred: Tensor,
        distogram_atom_idx: Tensor,
        token_attention_mask: Tensor,
        atom_to_token: Tensor,
        atom_attention_mask: Tensor,
        asym_id: Tensor,
        mol_type: Tensor,
        num_diffusion_samples: int = 1,
        relative_position_encoding: Tensor | None = None,
        token_bonds_encoding: Tensor | None = None,
    ) -> dict[str, Tensor]:
        # s_inputs: (b, l, d_inputs); z: (b, l, l, d_pair)
        # x_pred: (b, m, a, 3) or (b * m, a, 3)
        # distogram_atom_idx/token_attention_mask/asym_id/mol_type: (b, l)
        # atom_to_token/atom_attention_mask: (b, a)
        normalized_inputs = self.s_inputs_norm(s_inputs)  # (b, l, d_inputs)

        z_base = self.z_norm(z)  # (b, l, l, d_pair)
        if relative_position_encoding is not None:
            z_base = z_base + relative_position_encoding  # (b, l, l, d_pair)
        if token_bonds_encoding is not None:
            z_base = z_base + token_bonds_encoding  # (b, l, l, d_pair)
        z_base = z_base + self.s_to_z(normalized_inputs).unsqueeze(
            2
        )  # (b, l, l, d_pair)
        z_base = z_base + self.s_to_z_transpose(normalized_inputs).unsqueeze(
            1
        )  # (b, l, l, d_pair)
        z_base = z_base + self.s_to_z_prod_out(
            self.s_to_z_prod_in1(normalized_inputs)[:, :, None, :]
            * self.s_to_z_prod_in2(normalized_inputs)[:, None, :, :]
        )  # (b, l, l, d_pair)

        pair = self._repeat_batch(
            z_base, num_diffusion_samples
        )  # (b * m, l, l, d_pair)
        flattened_coords = self._flatten_sample_axis(x_pred)  # (b * m, a, 3)
        expanded_atom_to_token = self._repeat_batch(
            atom_to_token, num_diffusion_samples
        )  # (b * m, a)
        expanded_atom_mask = self._repeat_batch(
            atom_attention_mask, num_diffusion_samples
        )  # (b * m, a)
        expanded_rep_atom_index = self._repeat_batch(
            distogram_atom_idx, num_diffusion_samples
        ).long()  # (b * m, l)
        expanded_token_mask = self._repeat_batch(
            token_attention_mask, num_diffusion_samples
        )  # (b * m, l)
        expanded_batch_size = pair.shape[0]

        rep_coords = gather_rep_atom_coords(
            flattened_coords, expanded_rep_atom_index
        )  # (b * m, l, 3)
        rep_distances = torch.cdist(
            rep_coords, rep_coords, compute_mode="donot_use_mm_for_euclid_dist"
        )  # (b * m, l, l)
        distogram_bins = (
            (rep_distances.unsqueeze(-1) > self.boundaries).sum(dim=-1).long()
        )  # (b * m, l, l)
        pair = pair + self.dist_bin_pairwise_embed(
            distogram_bins
        )  # (b * m, l, l, d_pair)

        pair_mask = (
            expanded_token_mask[:, :, None].float()
            * expanded_token_mask[:, None, :].float()
        )  # (b * m, l, l)

        # Keep the pair residual in FP32 while refining the quadratic trunk in BF16.
        with torch.amp.autocast("cuda", enabled=pair.is_cuda, dtype=torch.bfloat16):
            pair_delta = self.folding_trunk(
                pair, pair_attention_mask=pair_mask
            )  # (b * m, l, l, d_pair)
        pair.add_(pair_delta.float())  # (b * m, l, l, d_pair)
        del pair_delta
        single = self.row_attention_pooling(
            pair, expanded_token_mask
        )  # (b * m, l, d_single)

        atom_mask_float = expanded_atom_mask.float()  # (b * m, a)
        atom_single = gather_token_to_atom(
            single, expanded_atom_to_token
        )  # (b * m, a, d_single)
        normalized_atom_single = self.plddt_ln(atom_single)  # (b * m, a, d_single)

        intra_token_index = _compute_intra_token_idx(
            expanded_atom_to_token
        )  # (b * m, a)
        intra_token_index = intra_token_index.clamp(
            max=self.plddt_weight.shape[0] - 1
        )  # (b * m, a)
        plddt_weights = self.plddt_weight[
            intra_token_index
        ]  # (b * m, a, d_single, n_plddt_bins)
        plddt_logits = torch.einsum(
            "...c,...cb->...b", normalized_atom_single, plddt_weights
        )  # (b * m, a, n_plddt_bins)
        plddt_per_atom = _categorical_mean(
            plddt_logits, start=0.0, end=1.0
        )  # (b * m, a)

        token_count = single.shape[1]
        plddt_sum = torch.zeros(
            expanded_batch_size,
            token_count,
            device=single.device,
            dtype=plddt_per_atom.dtype,
        )  # (b * m, l)
        atom_count = torch.zeros(
            expanded_batch_size,
            token_count,
            device=single.device,
            dtype=plddt_per_atom.dtype,
        )  # (b * m, l)
        typed_atom_mask = atom_mask_float.to(plddt_per_atom.dtype)  # (b * m, a)
        plddt_sum.scatter_add_(
            1, expanded_atom_to_token, plddt_per_atom * typed_atom_mask
        )
        atom_count.scatter_add_(1, expanded_atom_to_token, typed_atom_mask)
        plddt = plddt_sum / atom_count.clamp(min=1e-6)  # (b * m, l)

        complex_plddt = (plddt_per_atom * atom_mask_float).sum(dim=-1) / (
            atom_mask_float.sum(dim=-1) + CONFIDENCE_EPS
        )  # (b * m,)

        expanded_mol_type = self._repeat_batch(
            mol_type, num_diffusion_samples
        )  # (b * m, l)
        expanded_asym_id = self._repeat_batch(
            asym_id, num_diffusion_samples
        )  # (b * m, l)
        is_ligand = (expanded_mol_type == NONPOLYMER_ID).float()  # (b * m, l)
        inter_chain = (
            expanded_asym_id.unsqueeze(-1) != expanded_asym_id.unsqueeze(-2)
        ).float()  # (b * m, l, l)
        near_contact = (rep_distances < 8).float()  # (b * m, l, l)
        interface_per_token = (
            near_contact * inter_chain * (1.0 - is_ligand).unsqueeze(-1)
        ).amax(dim=-1)  # (b * m, l)
        iplddt_weight = torch.where(
            is_ligand.bool(),
            torch.full_like(interface_per_token, 2.0),
            interface_per_token,
        )  # (b * m, l)
        iplddt_weight_atoms = gather_token_to_atom(
            iplddt_weight.unsqueeze(-1), expanded_atom_to_token
        ).squeeze(-1)  # (b * m, a)
        atom_iplddt_weight = (
            atom_mask_float * iplddt_weight_atoms
        )  # (b * m, a)
        complex_iplddt = (plddt_per_atom * atom_iplddt_weight).sum(dim=-1) / (
            atom_iplddt_weight.sum(dim=-1) + CONFIDENCE_EPS
        )  # (b * m,)

        plddt_ca = plddt_per_atom.gather(
            1, expanded_rep_atom_index
        )  # (b * m, l)

        pae_logits = self.pae_head(
            self.pae_ln(pair)
        )  # (b * m, l, l, n_pae_bins)
        pae = _categorical_mean(
            pae_logits, start=0.0, end=32.0
        ).detach()  # (b * m, l, l)

        pde_logits = self.pde_head(
            self.pde_ln(pair)
        )  # (b * m, l, l, n_pde_bins)
        pde = _categorical_mean(
            pde_logits, start=0.0, end=32.0
        ).detach()  # (b * m, l, l)

        resolved_atom_single = self.resolved_ln(atom_single)  # (b * m, a, d_single)
        resolved_weights = self.resolved_weight[
            intra_token_index
        ]  # (b * m, a, d_single, 2)
        resolved_logits = torch.einsum(
            "...c,...cb->...b", resolved_atom_single, resolved_weights
        )  # (b * m, a, 2)

        n_bins = pae_logits.shape[-1]
        bin_width = 32.0 / n_bins
        bin_centers = torch.arange(
            0.5 * bin_width, 32.0, bin_width, device=pae_logits.device
        )  # (n_pae_bins,)
        token_mask_float = expanded_token_mask.float()  # (b * m, l)
        residue_count = token_mask_float.sum(dim=-1, keepdim=True)  # (b * m, 1)
        d0 = 1.24 * (residue_count.clamp(min=19) - 15) ** (1 / 3) - 1.8  # (b * m, 1)
        tm_per_bin = 1 / (1 + (bin_centers / d0) ** 2)  # (b * m, n_pae_bins)
        pae_probs = F.softmax(pae_logits, dim=-1)  # (b * m, l, l, n_pae_bins)
        tm_expected = (
            pae_probs * tm_per_bin[:, None, None, :]
        ).sum(dim=-1)  # (b * m, l, l)

        pair_mask_2d = token_mask_float.unsqueeze(-1) * token_mask_float.unsqueeze(
            -2
        )  # (b * m, l, l)
        ptm_per_row = (tm_expected * pair_mask_2d).sum(dim=-1) / (
            pair_mask_2d.sum(dim=-1) + CONFIDENCE_EPS
        )  # (b * m, l)
        ptm = ptm_per_row.max(dim=-1).values  # (b * m,)

        inter_chain_mask = (
            expanded_asym_id.unsqueeze(-1) != expanded_asym_id.unsqueeze(-2)
        ).float() * pair_mask_2d  # (b * m, l, l)
        iptm_per_row = (tm_expected * inter_chain_mask).sum(dim=-1) / (
            inter_chain_mask.sum(dim=-1) + CONFIDENCE_EPS
        )  # (b * m, l)
        iptm = iptm_per_row.max(dim=-1).values  # (b * m,)

        max_chain_id = (
            int(expanded_asym_id.max().item()) if expanded_batch_size > 0 else 0
        )
        chain_count = max_chain_id + 1
        pair_chains_iptm = torch.zeros(
            expanded_batch_size,
            chain_count,
            chain_count,
            device=tm_expected.device,
            dtype=tm_expected.dtype,
        )  # (b * m, k, k)
        for first_chain_index in range(chain_count):
            first_chain_mask = (
                (expanded_asym_id == first_chain_index).float() * token_mask_float
            )  # (b * m, l)
            if first_chain_mask.sum() == 0:
                continue
            for second_chain_index in range(chain_count):
                second_chain_mask = (
                    (expanded_asym_id == second_chain_index).float()
                    * token_mask_float
                )  # (b * m, l)
                chain_pair_mask = first_chain_mask.unsqueeze(
                    -1
                ) * second_chain_mask.unsqueeze(-2)  # (b * m, l, l)
                chain_pair_count = (
                    chain_pair_mask.sum(dim=(-1, -2)) + CONFIDENCE_EPS
                )  # (b * m,)
                pair_chains_iptm[:, first_chain_index, second_chain_index] = (
                    (tm_expected * chain_pair_mask).sum(dim=(-1, -2))
                    / chain_pair_count
                )

        return {
            "plddt_logits": plddt_logits,
            "plddt": plddt.detach(),
            "plddt_per_atom": plddt_per_atom.detach(),
            "plddt_ca": plddt_ca.detach(),
            "complex_plddt": complex_plddt.detach(),
            "complex_iplddt": complex_iplddt.detach(),
            "pae_logits": pae_logits,
            "pae": pae,
            "pde_logits": pde_logits,
            "pde": pde,
            "resolved_logits": resolved_logits,
            "ptm": ptm.detach(),
            "iptm": iptm.detach(),
            "pair_chains_iptm": pair_chains_iptm.detach(),
        }


def _inverse_softplus(value: float) -> float:
    return value + math.log(-math.expm1(-value))


class ESMFold2Model(PreTrainedModel):
    """ESMFold2-Fast all-atom structure prediction with an ESMC PLM backbone.

    This is the standard released ESMFold2 architecture (uses a linear-
    recurrent trunk, internally referred to as "parcae").

    Forward kwargs that callers commonly override:

    * ``num_loops`` (default ``config.num_loops``): trunk refinement
      loops.
    * ``num_diffusion_samples`` (default ``config.num_diffusion_samples``):
      parallel structure samples; the confidence head re-runs once per
      sample, so memory scales linearly. Pass ``1`` for cheap inference.
    * ``num_sampling_steps`` (default ``config.structure_head.inference_num_steps``):
      diffusion ODE solver steps. Lower for speed, higher for quality.

    Memory / perf knobs:

    * ``model.set_chunk_size(int|None)``: caps L^2 ops (triangle / OPM /
      pair transition) at this token-axis chunk. Default 64 fits
      L ~= 2k on an 80 GB GPU. Pass ``None`` for faster inference at L<600.
    * ``model.set_kernel_backend(None)``: kept for API compatibility. The
      minimal runtime uses PyTorch attention/feed-forward paths only.
    """

    config_class = ESMFold2Config
    _keys_to_ignore_on_load_unexpected = [r"\._extra_state$"]

    def __init__(self, config: ESMFold2Config) -> None:
        super().__init__(config)
        if config.type != "release":
            raise ValueError(
                "minimum_esmfold2 only implements the released ESMFold2-Fast "
                "architecture."
            )
        if config.msa_encoder.enabled:
            raise ValueError(
                "minimum_esmfold2 targets biohub/ESMFold2-Fast and does not "
                "implement the external MSA encoder."
            )

        d_inputs = config.inputs.d_inputs
        d_pair = config.d_pair

        self.inputs_embedder = InputsEmbedder(config)
        self.z_init_1 = nn.Linear(d_inputs, d_pair, bias=False)
        self.z_init_2 = nn.Linear(d_inputs, d_pair, bias=False)
        self.rel_pos = ResIdxAsymIdSymIdEntityIdEncoding(
            n_relative_residx_bins=config.n_relative_residx_bins,
            n_relative_chain_bins=config.n_relative_chain_bins,
            d_pair=d_pair,
        )
        self.token_bonds = nn.Linear(1, d_pair, bias=False)
        self.language_model = LanguageModelShim(
            d_z=d_pair, d_model=config.lm_d_model, num_layers=config.lm_num_layers
        )
        self._esmc: nn.Module | None = None
        self._esmc_fp8: bool = False

        trunk_config = config.folding_trunk
        self.folding_trunk = FoldingTrunk(
            n_layers=trunk_config.n_layers, d_pair=d_pair, expansion_ratio=4
        )
        if config.lm_encoder.enabled:
            self.lm_encoder: FoldingTrunk | None = FoldingTrunk(
                n_layers=config.lm_encoder.n_layers, d_pair=d_pair, expansion_ratio=4
            )
        else:
            self.lm_encoder = None

        self.parcae_input_norm = nn.LayerNorm(d_pair)
        self.parcae_log_a = nn.Parameter(torch.zeros(d_pair))
        parcae_decay_init = math.sqrt(1.0 / 5.0)
        parcae_delta_init = -math.log(parcae_decay_init)
        self.parcae_log_delta = nn.Parameter(
            torch.full(
                (d_pair,), _inverse_softplus(parcae_delta_init), dtype=torch.float32
            )
        )
        self.parcae_b_cont = nn.Parameter(torch.eye(d_pair))
        self.parcae_readout = nn.Linear(d_pair, d_pair, bias=False)
        nn.init.eye_(self.parcae_readout.weight)
        self.parcae_coda = FoldingTrunk(
            n_layers=config.parcae.coda_n_layers, d_pair=d_pair, expansion_ratio=4
        )

        self.structure_head = DiffusionStructureHead(config)
        self.distogram_head = nn.Linear(
            d_pair, config.structure_head.distogram_bins, bias=True
        )
        self.confidence_head = ConfidenceHead(config)
        self.msa_encoder = None

        self.post_init()

    def load_esmc(self, esmc_model_path: str, precision: str = "fp8") -> None:
        """Load the ESMC LM.

        ``precision``: ``"fp8"`` (default), ``"bf16"``, or ``"fp32"``.
        ``"fp8"`` is the paper inference path and requires an FP8-capable
        CUDA GPU plus TransformerEngine.
        """
        dtype_map = {
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
            "fp8": torch.bfloat16,  # underlying weights stay bf16, TE re-quantizes to fp8
        }
        if precision not in dtype_map:
            raise ValueError(
                f"precision must be one of {list(dtype_map)}, got {precision!r}"
            )
        if precision == "fp8":
            validate_esmc_fp8_runtime(self.device)
        dtype = dtype_map[precision]

        from .modeling_esmc import ESMCModel

        esmc = (
            ESMCModel.from_pretrained(esmc_model_path)
            .to(device=self.device, dtype=dtype)
            .eval()
        )
        for parameter in esmc.parameters():
            parameter.requires_grad_(False)

        if precision == "fp8":
            with torch.no_grad():
                convert_te_modules_to_fp8_inplace(esmc)
            self._esmc_fp8 = True
        else:
            self._esmc_fp8 = False

        self._esmc = esmc

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path, *args, load_esmc: bool = True, **kwargs
    ):
        esmc_precision = kwargs.pop("esmc_precision", "fp8")
        esmc_device = kwargs.pop("esmc_device", None)
        if cls is ESMFold2Model and "config" not in kwargs:
            config = ESMFold2Config.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
            if config.type == "experimental":
                raise ValueError(
                    "minimum_esmfold2 only implements the released "
                    "ESMFold2-Fast single-sequence architecture. Experimental "
                    "ESMFold2 checkpoints are outside this minimal package."
                )
            kwargs["config"] = config
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        if load_esmc:
            if esmc_device is not None:
                model = model.to(esmc_device)
            model.load_esmc(model.config.esmc_id, precision=esmc_precision)
        return model

    def set_kernel_backend(self, backend: str | None) -> None:
        """Validate the reference-only backend and propagate to submodules.

        Args:
            backend: must be ``None``. Optional accelerator-specific paths are
                intentionally not part of this minimal implementation.
        """
        self.folding_trunk.set_kernel_backend(backend)
        if self.lm_encoder is not None:
            self.lm_encoder.set_kernel_backend(backend)
        self.parcae_coda.set_kernel_backend(backend)
        self.confidence_head.set_kernel_backend(backend)
        self.structure_head.set_kernel_backend(backend)

    def apply_torch_compile(
        self, mode: str = "fixed_seqlen", dynamic: bool | None = None
    ) -> None:
        """Compile L^2-heavy blocks.

        ``mode='fixed_seqlen'`` recompiles per L; ``'dynamic_seqlen'``
        compiles once.
        """
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = 512  # type: ignore[attr-defined]
        torch._dynamo.config.accumulated_cache_size_limit = 512  # type: ignore[attr-defined]
        # The atom-attention path reads scalar tensor values.
        torch._dynamo.config.capture_scalar_outputs = True  # type: ignore[attr-defined]

        if dynamic is None:
            dynamic = mode == "dynamic_seqlen"
        kwargs: dict[str, bool] = {"dynamic": dynamic}

        from .modeling_blocks import (
            DiffusionModule,
            DiffusionTransformer,
            PairUpdateBlock,
        )

        compile_targets = (
            PairUpdateBlock,
            DiffusionTransformer,
            DiffusionModule,
        )

        def _maybe_compile(module: nn.Module) -> None:
            if isinstance(module, compile_targets):
                module.forward = torch.compile(module.forward, **kwargs)  # type: ignore[assignment]

        self.apply(_maybe_compile)

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self.folding_trunk.set_chunk_size(chunk_size)
        if self.lm_encoder is not None:
            self.lm_encoder.set_chunk_size(chunk_size)
        self.parcae_coda.set_chunk_size(chunk_size)
        self.confidence_head.set_chunk_size(chunk_size)

    def _compute_lm_hidden_states(
        self,
        input_ids: Tensor,
        asym_id: Tensor,
        residue_index: Tensor,
        mol_type: Tensor,
        tok_mask: Tensor,
    ) -> Tensor:
        # input_ids/asym_id/residue_index/mol_type/tok_mask: (b, l)
        assert self._esmc is not None
        fp8_pad_multiple = 8 if self._esmc_fp8 else None
        with lm_precision_context(self._esmc_fp8):
            return compute_lm_hidden_states(
                self._esmc,
                input_ids,
                asym_id,
                residue_index,
                mol_type,
                tok_mask,
                pad_to_multiple=fp8_pad_multiple,
            )  # (b, l, n_lm_layers + 1, d_lm)

    def _discretized_dynamics(self) -> tuple[Tensor, Tensor]:
        delta = F.softplus(self.parcae_log_delta)  # (d_pair,)
        decay = torch.exp(-delta * torch.exp(self.parcae_log_a))  # (d_pair,)
        input_matrix = delta[:, None] * self.parcae_b_cont  # (d_pair, d_pair)
        return decay, input_matrix

    def _init_pair_state(self, ref: Tensor) -> Tensor:
        # ref: (b, l, l, d_pair)
        std = math.sqrt(2.0 / (5.0 * ref.shape[-1]))
        pair_state = torch.empty_like(ref, dtype=torch.float32)  # (b, l, l, d_pair)
        nn.init.trunc_normal_(
            pair_state, mean=0.0, std=std, a=-3 * std, b=3 * std
        )
        return pair_state.to(dtype=ref.dtype)  # (b, l, l, d_pair)

    def _run_one_loop(
        self,
        z: Tensor,
        z_init: Tensor,
        lm_z: Tensor | None,
        pair_mask: Tensor,
        a: Tensor,
        b_mat: Tensor,
        total_steps: int,
    ) -> Tensor:
        # z/z_init/lm_z: (b, l, l, d_pair); pair_mask: (b, l, l)
        # a: (1, 1, 1, d_pair); b_mat: (d_pair, d_pair)
        lm_config = self.config.lm_encoder
        apply_per_loop_lm_dropout = (
            lm_z is not None
            and getattr(lm_config, "per_loop_lm_dropout", False)
            and getattr(lm_config, "lm_dropout", 0.0) > 0.0
        )
        lm_dropout_probability = getattr(lm_config, "lm_dropout", 0.0)

        for _ in range(total_steps):
            if apply_per_loop_lm_dropout:
                assert lm_z is not None
                loop_lm_z: Tensor | None = F.dropout(
                    lm_z, p=lm_dropout_probability, training=True
                )  # (b, l, l, d_pair)
            else:
                loop_lm_z = lm_z

            refined_lm_z: Tensor | None = None
            if loop_lm_z is not None and self.lm_encoder is not None:
                refined_lm_z = self.lm_encoder(
                    loop_lm_z.to(z_init.dtype), pair_attention_mask=pair_mask
                )  # (b, l, l, d_pair)

            pair_injection = z_init
            if loop_lm_z is not None and self.lm_encoder is None:
                pair_injection = pair_injection + loop_lm_z.to(
                    pair_injection.dtype
                )  # (b, l, l, d_pair)

            if refined_lm_z is not None:
                pair_injection = pair_injection + refined_lm_z.to(
                    pair_injection.dtype
                )  # (b, l, l, d_pair)

            normalized_injection = self.parcae_input_norm(
                pair_injection
            )  # (b, l, l, d_pair)
            z = a * z + F.linear(
                normalized_injection.to(z.dtype), b_mat
            )  # (b, l, l, d_pair)
            z = self.folding_trunk(
                z, pair_attention_mask=pair_mask
            )  # (b, l, l, d_pair)

        return z  # (b, l, l, d_pair)

    @torch.inference_mode()
    def forward(
        self,
        token_index: Tensor,
        residue_index: Tensor,
        asym_id: Tensor,
        sym_id: Tensor,
        entity_id: Tensor,
        mol_type: Tensor,
        res_type: Tensor,
        token_bonds: Tensor,
        token_attention_mask: Tensor,
        ref_pos: Tensor,
        ref_element: Tensor,
        ref_charge: Tensor,
        ref_atom_name_chars: Tensor,
        ref_space_uid: Tensor,
        atom_attention_mask: Tensor,
        atom_to_token: Tensor,
        distogram_atom_idx: Tensor,
        deletion_mean: Tensor | None = None,
        msa: Tensor | None = None,
        msa_attention_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
        lm_hidden_states: Tensor | None = None,
        num_loops: int | None = None,
        num_diffusion_samples: int | None = None,
        num_sampling_steps: int | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        # Token tensors are (b, l); atom tensors use atom axis a.
        # token_bonds: (b, l, l, 1); ref_pos: (b, a, 3)
        # ref_atom_name_chars: (b, a, 4); msa: (b, s, l)
        token_mask = token_attention_mask  # (b, l)
        atom_mask = atom_attention_mask  # (b, a)
        representative_atom_index = distogram_atom_idx  # (b, l)

        n_loops: int = num_loops if num_loops is not None else self.config.num_loops
        n_samples: int = (
            num_diffusion_samples
            if num_diffusion_samples is not None
            else self.config.num_diffusion_samples
        )
        total_steps = max(1, n_loops + 1)

        if res_type.dim() == 2:
            residue_type_features = F.one_hot(
                res_type.long(), num_classes=NUM_RES_TYPES
            ).float()  # (b, l, r)
            residue_type_features = (
                residue_type_features * token_mask.unsqueeze(-1).float()
            )  # (b, l, r)
        else:
            residue_type_features = res_type.float()  # (b, l, r)

        if msa is not None:
            msa_profile = F.one_hot(
                msa.long(), num_classes=NUM_RES_TYPES
            ).float()  # (b, s, l, r)
            if msa_attention_mask is not None:
                msa_mask = msa_attention_mask.float().unsqueeze(-1)  # (b, s, l, 1)
                msa_profile = msa_profile * msa_mask  # (b, s, l, r)
                valid_sequence_count = (
                    msa_attention_mask.float().sum(dim=1).clamp(min=1)
                )  # (b, l)
                profile = msa_profile.sum(dim=1) / valid_sequence_count.unsqueeze(
                    -1
                )  # (b, l, r)
            else:
                profile = msa_profile.mean(dim=1)  # (b, l, r)
        else:
            profile = residue_type_features

        if deletion_mean is None:
            deletion_mean = torch.zeros(
                res_type.shape[0], res_type.shape[1], device=res_type.device
            )  # (b, l)

        ref_element_features = F.one_hot(
            ref_element.long(), num_classes=MAX_ATOMIC_NUMBER
        ).float()  # (b, a, e)
        ref_atom_name_features = F.one_hot(
            ref_atom_name_chars.long(), num_classes=CHAR_VOCAB_SIZE
        ).float()  # (b, a, 4, c)
        atom_mask_float = atom_mask.float()  # (b, a)
        ref_element_features = (
            ref_element_features * atom_mask_float.unsqueeze(-1)
        )  # (b, a, e)
        ref_atom_name_features = ref_atom_name_features * atom_mask_float.unsqueeze(
            -1
        ).unsqueeze(-1)  # (b, a, 4, c)
        atom_to_token = atom_to_token * atom_mask.long()  # (b, a)

        use_amp = ref_pos.device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            x_inputs = self.inputs_embedder(
                aatype=residue_type_features,
                profile=profile.float(),
                deletion_mean=deletion_mean.float(),
                ref_pos=ref_pos,
                atom_attention_mask=atom_mask,
                ref_space_uid=ref_space_uid,
                ref_charge=ref_charge,
                ref_element=ref_element_features,
                ref_atom_name_chars=ref_atom_name_features,
                atom_to_token=atom_to_token,
            )  # (b, l, d_inputs)

            z_init = self.z_init_1(x_inputs).unsqueeze(2) + self.z_init_2(
                x_inputs
            ).unsqueeze(1)  # (b, l, l, d_pair)

            relative_position_encoding = self.rel_pos(
                residue_index=residue_index,
                asym_id=asym_id,
                sym_id=sym_id,
                entity_id=entity_id,
                token_index=token_index,
            )  # (b, l, l, d_pair)
            token_bonds_encoding = self.token_bonds(
                token_bonds.float()
            )  # (b, l, l, d_pair)
            z_init = (
                z_init + relative_position_encoding + token_bonds_encoding
            )  # (b, l, l, d_pair)

            if (
                lm_hidden_states is None
                and input_ids is not None
                and self._esmc is not None
            ):
                lm_hidden_states = self._compute_lm_hidden_states(
                    input_ids, asym_id, residue_index, mol_type, token_mask
                )  # (b, l, n_lm_layers + 1, d_lm)
            lm_z: Tensor | None = None
            if lm_hidden_states is not None:
                lm_z = self.language_model(
                    lm_hidden_states.detach()
                )  # (b, l, l, d_pair)
            del lm_hidden_states

            pair_mask = (
                token_mask[:, :, None].float() * token_mask[:, None, :].float()
            )  # (b, l, l)

            z = self._init_pair_state(z_init)  # (b, l, l, d_pair)

            decay, input_matrix = self._discretized_dynamics()
            decay = decay.view(1, 1, 1, -1).to(
                device=z.device, dtype=z.dtype
            )  # (1, 1, 1, d_pair)
            input_matrix = input_matrix.to(
                device=z.device, dtype=z.dtype
            )  # (d_pair, d_pair)

            z = self._run_one_loop(
                z=z,
                z_init=z_init,
                lm_z=lm_z,
                pair_mask=pair_mask,
                a=decay,
                b_mat=input_matrix,
                total_steps=total_steps,
            )  # (b, l, l, d_pair)
            del z_init, lm_z, decay, input_matrix

            z = self.parcae_readout(z)  # (b, l, l, d_pair)
            z = self.parcae_coda(
                z, pair_attention_mask=pair_mask
            )  # (b, l, l, d_pair)

            z = z.float()  # (b, l, l, d_pair)
        distogram_logits = self.distogram_head(
            z + z.transpose(-2, -3)
        )  # (b, l, l, n_distogram_bins)

        structure_output = self.structure_head.sample(
            z_trunk=z,
            s_inputs=x_inputs,
            s_trunk=None,
            relative_position_encoding=relative_position_encoding,
            ref_pos=ref_pos,
            ref_charge=ref_charge,
            ref_mask=atom_mask,
            ref_element=ref_element_features,
            ref_atom_name_chars=ref_atom_name_features,
            ref_space_uid=ref_space_uid,
            tok_idx=atom_to_token,
            asym_id=asym_id,
            residue_index=residue_index,
            entity_id=entity_id,
            token_index=token_index,
            sym_id=sym_id,
            token_attention_mask=token_mask,
            num_diffusion_samples=n_samples,
            num_sampling_steps=num_sampling_steps,
            return_atom_repr=False,
            denoising_early_exit_rmsd=None,
        )

        sample_coords = structure_output[
            "sample_atom_coords"
        ]  # (b * n_samples, a, 3)
        assert sample_coords is not None
        output: dict[str, Tensor] = {"distogram_logits": distogram_logits}
        output["sample_atom_coords"] = sample_coords

        confidence_output = self.confidence_head(
            s_inputs=x_inputs.detach(),
            z=z.detach().float(),
            x_pred=sample_coords.detach(),
            distogram_atom_idx=representative_atom_index,
            token_attention_mask=token_mask,
            atom_to_token=atom_to_token,
            atom_attention_mask=atom_mask,
            asym_id=asym_id,
            mol_type=mol_type,
            num_diffusion_samples=n_samples,
            relative_position_encoding=relative_position_encoding.detach(),
            token_bonds_encoding=token_bonds_encoding.detach(),
        )
        output.update(confidence_output)
        output["atom_pad_mask"] = (
            atom_mask.unsqueeze(0) if atom_mask.dim() == 1 else atom_mask
        )  # (b, a)
        output["residue_index"] = residue_index
        output["entity_id"] = entity_id
        return output

    @torch.no_grad()
    def infer_protein(
        self,
        seq: str,
        **forward_kwargs: object,
    ) -> dict[str, Tensor]:
        from .protein_features import (
            OUTPUT_TO_PDB_FEATURE_KEYS,
            prepare_protein_features,
        )

        features = prepare_protein_features(seq)
        features = {k: v.to(self.device) for k, v in features.items()}
        output = self(**features, **forward_kwargs)
        for key in OUTPUT_TO_PDB_FEATURE_KEYS:
            output[key] = features[key]
        return output

    def infer_protein_as_pdb(
        self,
        seq: str,
        **forward_kwargs: object,
    ) -> str:
        return self.output_to_pdb(self.infer_protein(seq, **forward_kwargs))

    @staticmethod
    def output_to_pdb(output: dict[str, Tensor]) -> str:
        from .protein_features import output_to_pdb as _output_to_pdb

        return _output_to_pdb(output)
