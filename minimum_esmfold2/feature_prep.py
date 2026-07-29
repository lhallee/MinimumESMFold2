"""Feature-preparation modules before ESMFold2 folding."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .configs import ESMFold2Config
from .constants import NUM_RES_TYPES
from .feedforward import SwiGLUMLP
from .utils import _seed_context


class RowAttentionPooling(nn.Module):
    """Pool each pair row into one single representation."""

    def __init__(self, d_pair: int, d_single: int) -> None:
        super().__init__()
        self.attn_proj = nn.Linear(d_pair, 1, bias=False)
        self.out_proj = nn.Linear(d_pair, d_single, bias=False)

    def forward(self, z: Tensor, mask: Tensor) -> Tensor:
        # z: (b, l, l, d_pair); mask: (b, l)
        scores = self.attn_proj(z).squeeze(-1)  # (b, l, l)
        mask_bias = torch.where(
            mask[:, None, :].bool(),
            torch.zeros_like(scores),
            torch.full_like(scores, -1e9),
        )  # (b, l, l)
        scores = scores + mask_bias  # (b, l, l)
        weights = F.softmax(scores, dim=-1)  # (b, l, l)
        pooled = torch.einsum("bnm,bnmd->bnd", weights, z)  # (b, l, d_pair)
        return self.out_proj(pooled)  # (b, l, d_single)


class InputsEmbedder(nn.Module):
    """Combine atom-attention features with residue and MSA features."""

    def __init__(self, config: ESMFold2Config) -> None:
        super().__init__()
        from .blocks import ESMFold2AtomEncoder

        swa_cfg = config.inputs.atom_encoder

        self.atom_attention_encoder = ESMFold2AtomEncoder(
            d_atom=swa_cfg.d_atom,
            d_token=swa_cfg.d_token,
            n_blocks=swa_cfg.n_blocks,
            n_heads=swa_cfg.n_heads,
            swa_window_size=swa_cfg.swa_window_size,
            expansion_ratio=swa_cfg.expansion_ratio,
            structure_prediction=False,
            spatial_rope_base_frequency=swa_cfg.spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=swa_cfg.n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=swa_cfg.n_uid_rope_pairs,
            uid_rope_base_frequency=swa_cfg.uid_rope_base_frequency,
        )

    def forward(
        self,
        aatype: Tensor,
        profile: Tensor,
        deletion_mean: Tensor,
        ref_pos: Tensor,
        atom_attention_mask: Tensor,
        ref_space_uid: Tensor,
        ref_charge: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        atom_to_token: Tensor,
    ) -> Tensor:
        """Embed inputs into per-token features.

        Returns:
            ``(b, l, d_inputs)`` concatenation of atom encoding, aatype, profile,
            and deletion_mean.
        """
        # aatype/profile: (b, l, r); deletion_mean: (b, l)
        # ref_pos: (b, a, 3); atom_attention_mask/ref_space_uid: (b, a)
        # ref_charge: (b, a); ref_element: (b, a, e)
        # ref_atom_name_chars: (b, a, 4, c); atom_to_token: (b, a)
        a, _q, _c, _attn_params, _intermediates = self.atom_attention_encoder(
            ref_pos=ref_pos,
            atom_attention_mask=atom_attention_mask,
            ref_space_uid=ref_space_uid,
            ref_charge=ref_charge,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            atom_to_token=atom_to_token,
        )  # a: (b, l, d_atom_token)
        return torch.cat(
            [a, aatype, profile, deletion_mean.unsqueeze(-1)], dim=-1
        )  # (b, l, d_inputs)

class ResIdxAsymIdSymIdEntityIdEncoding(nn.Module):
    """Encode pairwise residue, token, chain, and entity relationships.

    ``embed.weight`` has shape ``(d_pair, n_features)``, where
    ``n_features = 2 * (2 * r_bins + 2) + 1 + (2 * c_bins + 2)``.
    """

    def __init__(
        self,
        n_relative_residx_bins: int = 32,
        n_relative_chain_bins: int = 2,
        d_pair: int = 256,
    ) -> None:
        super().__init__()
        self.n_relative_residx_bins = n_relative_residx_bins
        self.n_relative_chain_bins = n_relative_chain_bins
        self.d_pair = d_pair

        n_feats_residue = 2 * n_relative_residx_bins + 2
        n_feats_token = 2 * n_relative_residx_bins + 2
        n_feats_chain = 2 * n_relative_chain_bins + 2
        n_feats_same_entity = 1
        total_feats = (
            n_feats_residue + n_feats_token + n_feats_chain + n_feats_same_entity
        )
        self.embed = nn.Linear(total_feats, d_pair, bias=False)

    def forward(
        self,
        residue_index: Tensor,
        asym_id: Tensor,
        sym_id: Tensor,
        entity_id: Tensor,
        token_index: Tensor,
    ) -> Tensor:
        # residue_index/asym_id/sym_id/entity_id/token_index: (b, l)
        same_chain = asym_id.unsqueeze(2) == asym_id.unsqueeze(1)  # (b, l, l)
        same_residue = (
            residue_index.unsqueeze(2) == residue_index.unsqueeze(1)
        )  # (b, l, l)
        same_entity = entity_id.unsqueeze(2) == entity_id.unsqueeze(1)  # (b, l, l)

        residue_offset = residue_index.unsqueeze(2) - residue_index.unsqueeze(
            1
        )  # (b, l, l)
        residue_offset = torch.clip(
            residue_offset + self.n_relative_residx_bins,
            0,
            2 * self.n_relative_residx_bins,
        )  # (b, l, l)
        residue_offset = torch.where(
            same_chain, residue_offset, 2 * self.n_relative_residx_bins + 1
        )  # (b, l, l)
        relative_residue_features = F.one_hot(
            residue_offset, 2 * self.n_relative_residx_bins + 2
        )  # (b, l, l, 2 * r_bins + 2)

        token_offset = torch.clip(
            token_index.unsqueeze(2)
            - token_index.unsqueeze(1)
            + self.n_relative_residx_bins,
            0,
            2 * self.n_relative_residx_bins,
        )  # (b, l, l)
        token_offset = torch.where(
            same_chain & same_residue,
            token_offset,
            2 * self.n_relative_residx_bins + 1,
        )  # (b, l, l)
        relative_token_features = F.one_hot(
            token_offset, 2 * self.n_relative_residx_bins + 2
        )  # (b, l, l, 2 * r_bins + 2)

        chain_offset = torch.clip(
            sym_id.unsqueeze(2) - sym_id.unsqueeze(1) + self.n_relative_chain_bins,
            0,
            2 * self.n_relative_chain_bins,
        )  # (b, l, l)
        chain_offset = torch.where(
            same_chain, 2 * self.n_relative_chain_bins + 1, chain_offset
        )  # (b, l, l)
        relative_chain_features = F.one_hot(
            chain_offset, 2 * self.n_relative_chain_bins + 2
        )  # (b, l, l, 2 * c_bins + 2)

        pair_features = torch.cat(
            [
                relative_residue_features.float(),
                relative_token_features.float(),
                same_entity.float().unsqueeze(-1),
                relative_chain_features.float(),
            ],
            dim=-1,
        )  # (b, l, l, n_features)

        return self.embed(pair_features)  # (b, l, l, d_pair)

class SingleToPair(nn.Module):
    """Build pair features from projected single representations."""

    def __init__(self, input_dim: int, downproject_dim: int, output_dim: int) -> None:
        super().__init__()
        self.downproject = nn.Linear(input_dim, downproject_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(2 * downproject_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (b, l, d_input)
        x = self.downproject(x)  # (b, l, d_downproject)
        x = torch.cat(
            [(x.unsqueeze(2) * x.unsqueeze(1)), (x.unsqueeze(2) - x.unsqueeze(1))],
            dim=3,
        )  # (b, l, l, 2 * d_downproject)
        return self.output_mlp(x)  # (b, l, l, d_output)


class LanguageModelShim(nn.Module):
    """Combine ESMC layers and project them into pair features."""

    def __init__(
        self, d_z: int = 256, d_model: int = 2560, num_layers: int = 80
    ) -> None:
        super().__init__()

        self.base_z_mlp = nn.Sequential(SingleToPair(d_z, d_z, d_z), nn.LayerNorm(d_z))
        self.base_z_linear = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_z, bias=False)
        )
        self.base_z_combine = nn.Parameter(torch.zeros(num_layers + 1))

    def forward(self, hidden_states: Tensor, *, lm_dropout: float = 0.0) -> Tensor:
        """Project pre-computed ESMC hidden states to pair representation.

        Args:
            hidden_states: ``(b, l, n_layers + 1, d_model)`` from ESMC 6B.
            lm_dropout: Dropout probability applied to the pair
                representation after ``base_z_mlp``.

        Returns:
            ``(b, l, l, d_z)`` pair representation.
        """
        lm_z = self.base_z_linear(hidden_states)  # (b, l, n_layers + 1, d_z)
        layer_weights = self.base_z_combine.softmax(0)  # (n_layers + 1,)
        lm_z = (layer_weights @ lm_z).squeeze(-2)  # (b, l, d_z)
        lm_z = self.base_z_mlp(lm_z)  # (b, l, l, d_z)
        if lm_dropout > 0:
            lm_z = F.dropout(lm_z, p=lm_dropout, training=True)  # (b, l, l, d_z)
        return lm_z  # (b, l, l, d_z)

def compute_lm_hidden_states(
    esmc: nn.Module,
    input_ids: Tensor,
    asym_id: Tensor,
    residue_index: Tensor,
    mol_type: Tensor,
    token_mask: Tensor,
    pad_to_multiple: int | None = None,
) -> Tensor:
    """Return ESMC states as ``(b, l, n_layers + 1, d_model)``.

    Atom-tokenized modified residues (HYP, MSE, ACE, NH2, ...) span multiple
    structure tokens but share a single ``(asym_id, residue_index)`` key.
    ESMC receives one token per residue; its outputs are scattered back to all
    matching structure tokens.
    """
    # input_ids/asym_id/residue_index/mol_type/token_mask: (b, l)
    batch_size, token_count = input_ids.shape
    device = input_ids.device
    protein_mask = (mol_type == 0) & token_mask  # (b, l)

    lm_sequences: list[Tensor] = []
    lm_lengths: list[int] = []
    expand_maps: list[Tensor] = []
    for batch_index in range(batch_size):
        batch_protein_mask = protein_mask[batch_index]  # (l,)
        protein_ids = input_ids[batch_index][batch_protein_mask]  # (p,)
        protein_asym_id = asym_id[batch_index][batch_protein_mask]  # (p,)
        protein_residue_index = residue_index[batch_index][
            batch_protein_mask
        ]  # (p,)

        # Collapse atom-expanded residues while preserving input order.
        residue_keys = torch.stack(
            (protein_asym_id, protein_residue_index), dim=1
        )  # (p, 2)
        unique_residue_keys, inverse_residue_index = torch.unique(
            residue_keys, dim=0, return_inverse=True
        )  # (u, 2), (p,)
        unique_residue_count = unique_residue_keys.size(0)
        protein_positions = torch.arange(
            residue_keys.size(0), device=device, dtype=torch.long
        )  # (p,)
        first_residue_positions = torch.full(
            (unique_residue_count,),
            residue_keys.size(0),
            device=device,
            dtype=torch.long,
        )  # (u,)
        first_residue_positions.scatter_reduce_(
            0,
            inverse_residue_index,
            protein_positions,
            reduce="amin",
            include_self=True,
        )
        ordered_residues = torch.argsort(first_residue_positions)  # (u,)
        ordered_first_positions = first_residue_positions[ordered_residues]  # (u,)
        collapsed_ids = protein_ids[ordered_first_positions]  # (u,)
        collapsed_asym_id = protein_asym_id[ordered_first_positions]  # (u,)
        residue_order = torch.empty_like(ordered_residues)  # (u,)
        residue_order[ordered_residues] = torch.arange(
            unique_residue_count, device=device, dtype=torch.long
        )
        ordered_inverse_index = residue_order[inverse_residue_index]  # (p,)

        # Insert BOS/EOS boundaries between chains.
        chain_ids = collapsed_asym_id.unique(sorted=True)  # (k,)
        sequence_parts: list[Tensor] = [
            torch.tensor([0], device=device, dtype=protein_ids.dtype)
        ]
        collapsed_to_lm_position = torch.empty(
            unique_residue_count, device=device, dtype=torch.long
        )  # (u,)
        lm_cursor = 1
        for chain_index, chain_id in enumerate(chain_ids):
            chain_residue_indices = (
                (collapsed_asym_id == chain_id).nonzero(as_tuple=True)[0]
            )  # (u_chain,)
            sequence_parts.append(collapsed_ids[chain_residue_indices])
            collapsed_to_lm_position[chain_residue_indices] = torch.arange(
                lm_cursor,
                lm_cursor + chain_residue_indices.shape[0],
                device=device,
                dtype=torch.long,
            )
            lm_cursor += chain_residue_indices.shape[0]
            if chain_index < len(chain_ids) - 1:
                sequence_parts.append(
                    torch.tensor([2, 0], device=device, dtype=protein_ids.dtype)
                )
                lm_cursor += 2
        sequence_parts.append(
            torch.tensor([2], device=device, dtype=protein_ids.dtype)
        )
        lm_sequence = torch.cat(sequence_parts)  # (l_lm_batch,)
        lm_sequences.append(lm_sequence)
        lm_lengths.append(lm_sequence.shape[0])

        protein_token_positions = batch_protein_mask.nonzero(as_tuple=True)[0]  # (p,)
        expand_map = torch.full(
            (token_count,), -1, device=device, dtype=torch.long
        )  # (l,)
        expand_map[protein_token_positions] = collapsed_to_lm_position[
            ordered_inverse_index
        ]
        expand_maps.append(expand_map)

    # Pad the ESMC batch. FP8 kernels require prod(shape[:-1]) % 8 == 0.
    padded_lm_length = max(lm_lengths)
    if pad_to_multiple is not None and pad_to_multiple > 1:
        padded_lm_length = (
            (padded_lm_length + pad_to_multiple - 1) // pad_to_multiple
        ) * pad_to_multiple
    lm_input_ids = torch.full(
        (batch_size, padded_lm_length),
        1,
        device=device,
        dtype=input_ids.dtype,
    )  # (b, l_lm); PAD=1
    for batch_index in range(batch_size):
        lm_input_ids[batch_index, : lm_lengths[batch_index]] = lm_sequences[
            batch_index
        ]

    sequence_id = (lm_input_ids == 0).cumsum(dim=1) - 1  # (b, l_lm); BOS=0
    sequence_id = sequence_id.masked_fill(
        lm_input_ids == 1, -1
    )  # (b, l_lm); PAD=-1

    # Run ESMC once for the padded batch.
    with torch.inference_mode():
        esmc_output = esmc(
            input_ids=lm_input_ids, sequence_id=sequence_id, output_hidden_states=True
        )

    hidden_states = esmc_output.hidden_states  # (n_layers + 1, b, l_lm, d_model)
    layer_count, _, _, hidden_dim = hidden_states.shape
    expanded_hidden_states = torch.zeros(
        batch_size,
        token_count,
        layer_count,
        hidden_dim,
        device=device,
        dtype=hidden_states.dtype,
    )  # (b, l, n_layers + 1, d_model)

    # Scatter residue states back to the structure-token layout.
    for batch_index in range(batch_size):
        batch_protein_mask = protein_mask[batch_index]  # (l,)
        lm_positions = expand_maps[batch_index][batch_protein_mask]  # (p,)
        gathered_states = hidden_states[
            :, batch_index, lm_positions, :
        ].permute(1, 0, 2)  # (p, n_layers + 1, d_model)
        protein_token_positions = batch_protein_mask.nonzero(as_tuple=True)[0]  # (p,)
        expanded_hidden_states[batch_index, protein_token_positions] = gathered_states

    return expanded_hidden_states.detach()  # (b, l, n_layers + 1, d_model)

