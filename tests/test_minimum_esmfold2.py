import inspect
import re

import pytest
import torch
import transformers
from pathlib import Path
from packaging.version import Version
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel
from transformers.modeling_utils import PreTrainedModel

from minimum_esmfold2 import (
    ESMCConfig,
    ESMCModel,
    ESMFold2Config,
    ESMFold2Model,
    esmc,
    prepare_protein_features,
    register_with_transformers,
)
from minimum_esmfold2 import modeling_esmc as local_esmc
from minimum_esmfold2 import attention as local_attention
from minimum_esmfold2.attention import SWA3DRoPEAttention


def test_config_matches_fast_release_core_fields() -> None:
    config = ESMFold2Config(
        architectures=["ESMFold2Model"],
        confidence_head={
            "distogram_bins": 39,
            "max_dist": 50.75,
            "min_dist": 3.25,
        },
        folding_trunk={"dropout": 0.25, "n_heads": 8, "n_layers": 24},
        msa_encoder={"enabled": False},
        num_diffusion_samples=32,
        num_loops=3,
        structure_head={
            "distogram_bins": 64,
            "gamma_0": 0.8,
            "gamma_min": 1.0,
            "inference_num_steps": 14,
            "inference_p": 7.0,
            "noise_scale": 1.003,
            "step_scale": 1.5,
        },
        type="release",
    )

    as_dict = config.to_dict()
    assert as_dict["model_type"] == "esmfold2"
    assert as_dict["type"] == "release"
    assert as_dict["folding_trunk"]["n_layers"] == 24
    assert as_dict["msa_encoder"]["enabled"] is False
    assert as_dict["confidence_head"]["distogram_bins"] == 39


def test_prepare_protein_features_shapes_and_dtypes() -> None:
    features = prepare_protein_features("ACDX")

    assert features["token_index"].shape == (1, 4)
    assert features["ref_pos"].shape[-1] == 3
    assert features["ref_pos"].shape[1] % 32 == 0
    assert features["msa"].shape == (1, 1, 4)
    assert features["token_bonds"].shape == (1, 4, 4, 1)
    assert features["input_ids"].dtype == torch.int64
    assert features["atom_attention_mask"].dtype == torch.bool


def test_local_auto_registration() -> None:
    register_with_transformers()
    register_with_transformers()

    config = AutoConfig.for_model("esmfold2", type="release")
    assert isinstance(config, ESMFold2Config)
    assert AutoModel._model_mapping[type(config)] is ESMFold2Model
    assert AutoConfig.for_model("esmc").__class__ is ESMCConfig
    assert AutoModel._model_mapping[ESMCConfig] is ESMCModel


def test_model_instantiates_fast_config_without_msa_encoder() -> None:
    config = ESMFold2Config(msa_encoder={"enabled": False}, type="release")
    model = ESMFold2Model(config)

    assert model.msa_encoder is None
    assert len(model.folding_trunk.blocks) == 24


def test_model_rejects_external_msa_encoder_scope() -> None:
    config = ESMFold2Config(msa_encoder={"enabled": True}, type="release")

    with pytest.raises(ValueError, match="external MSA encoder"):
        ESMFold2Model(config)


def test_esmc_load_defaults_to_fp8() -> None:
    precision = inspect.signature(ESMFold2Model.load_esmc).parameters["precision"]

    assert precision.default == "fp8"


def test_from_pretrained_defaults_esmc_precision_to_fp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}
    config = ESMFold2Config(msa_encoder={"enabled": False}, type="release")

    def fake_base_from_pretrained(cls, *args, **kwargs):
        return cls(kwargs["config"])

    def fake_load_esmc(self, esmc_model_path, precision="fp8"):
        captured["path"] = esmc_model_path
        captured["precision"] = precision

    monkeypatch.setattr(
        PreTrainedModel,
        "from_pretrained",
        classmethod(fake_base_from_pretrained),
    )
    monkeypatch.setattr(ESMFold2Model, "load_esmc", fake_load_esmc)

    ESMFold2Model.from_pretrained("unused", config=config, load_esmc=True)

    assert captured == {"path": config.esmc_id, "precision": "fp8"}


def _runtime_supports_fp8_esmc() -> bool:
    if not torch.cuda.is_available() or not esmc.TE_AVAILABLE:
        return False
    return torch.cuda.get_device_capability(0) >= esmc._MIN_FP8_CUDA_CAPABILITY


@pytest.mark.skipif(
    _runtime_supports_fp8_esmc(),
    reason="this test covers non-FP8 runtime failure behavior",
)
def test_fp8_esmc_fails_fast_without_supported_runtime() -> None:
    config = ESMFold2Config(msa_encoder={"enabled": False}, type="release")
    model = ESMFold2Model(config)

    with pytest.raises(RuntimeError, match="ESMC FP8 inference requires"):
        model.load_esmc("unused", precision="fp8")
    assert model._esmc is None


def make_tiny_esmc(*, n_layers: int = 2) -> ESMCModel:
    config = ESMCConfig(
        vocab_size=16,
        d_model=16,
        n_heads=4,
        n_layers=n_layers,
        pad_token_id=1,
    )
    return ESMCModel(config).eval()


def test_local_esmc_hidden_state_contract() -> None:
    model = make_tiny_esmc()
    input_ids = torch.tensor([[0, 4, 5, 2], [0, 7, 2, 1]])

    output = model(input_ids, output_hidden_states=True)

    assert output.last_hidden_state.shape == (2, 4, 16)
    assert output.hidden_states.shape == (3, 2, 4, 16)
    assert torch.equal(output.hidden_states[0], model.embed(input_ids))
    assert torch.equal(output.hidden_states[-1], output.last_hidden_state)


def test_local_esmc_sequence_id_isolates_chains() -> None:
    model = make_tiny_esmc()
    sequence_id = torch.tensor([[0, 0, 1, 1]])
    original = torch.tensor([[0, 4, 0, 5]])
    changed = torch.tensor([[0, 4, 8, 9]])

    original_output = model(original, sequence_id=sequence_id).last_hidden_state
    changed_output = model(changed, sequence_id=sequence_id).last_hidden_state

    assert torch.equal(original_output[:, :2], changed_output[:, :2])
    assert not torch.equal(original_output[:, 2:], changed_output[:, 2:])


def test_local_esmc_state_dict_uses_plain_pytorch_layout() -> None:
    model = make_tiny_esmc(n_layers=1)
    keys = set(model.state_dict())

    expected = {
        "embed.weight",
        "transformer.blocks.0.attn.layernorm_qkv.0.weight",
        "transformer.blocks.0.attn.layernorm_qkv.0.bias",
        "transformer.blocks.0.attn.layernorm_qkv.1.weight",
        "transformer.blocks.0.attn.q_ln.weight",
        "transformer.blocks.0.attn.k_ln.weight",
        "transformer.blocks.0.attn.out_proj.weight",
        "transformer.blocks.0.ffn.0.weight",
        "transformer.blocks.0.ffn.0.bias",
        "transformer.blocks.0.ffn.1.weight",
        "transformer.blocks.0.ffn.3.weight",
        "transformer.norm.weight",
    }
    assert keys == expected


def test_local_esmc_maps_canonical_fused_checkpoint_keys() -> None:
    key = "transformer.blocks.7.ffn.fc1_weight"
    for pattern, replacement in ESMCModel._checkpoint_conversion_mapping.items():
        remapped_key, substitutions = re.subn(pattern, replacement, key)
        if substitutions:
            break
    else:
        pytest.fail(f"No checkpoint conversion matched {key!r}")

    assert remapped_key == "transformer.blocks.7.ffn.1.weight"


def test_local_esmc_loader_applies_checkpoint_key_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_from_pretrained(cls, *args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        PreTrainedModel,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )

    ESMCModel.from_pretrained("unused")

    assert captured["key_mapping"] is ESMCModel._checkpoint_conversion_mapping


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.6"),
    reason="checkpoint key_mapping requires Transformers 4.57.6 or newer",
)
def test_local_esmc_loads_canonical_fused_checkpoint(tmp_path: Path) -> None:
    model = make_tiny_esmc(n_layers=1)
    model.config.save_pretrained(tmp_path)
    plain_to_canonical_key_parts = {
        ".attn.layernorm_qkv.0.weight": ".attn.layernorm_qkv.layer_norm_weight",
        ".attn.layernorm_qkv.0.bias": ".attn.layernorm_qkv.layer_norm_bias",
        ".attn.layernorm_qkv.1.weight": ".attn.layernorm_qkv.weight",
        ".ffn.0.weight": ".ffn.layer_norm_weight",
        ".ffn.0.bias": ".ffn.layer_norm_bias",
        ".ffn.1.weight": ".ffn.fc1_weight",
        ".ffn.3.weight": ".ffn.fc2_weight",
    }
    canonical_state_dict: dict[str, torch.Tensor] = {}
    for plain_key, parameter in model.state_dict().items():
        canonical_key = plain_key
        for plain_part, canonical_part in plain_to_canonical_key_parts.items():
            canonical_key = canonical_key.replace(plain_part, canonical_part)
        canonical_state_dict[f"esmc.{canonical_key}"] = parameter

    # TransformerEngine checkpoints include per-module metadata that PyTorch ignores.
    canonical_state_dict[
        "esmc.transformer.blocks.0.attn.out_proj._extra_state"
    ] = torch.tensor(0)
    save_file(
        canonical_state_dict,
        tmp_path / "model.safetensors",
        metadata={"format": "pt"},
    )

    loaded, loading_info = ESMCModel.from_pretrained(
        tmp_path,
        output_loading_info=True,
    )

    assert loading_info["missing_keys"] == []
    assert loading_info["unexpected_keys"] == []
    assert loading_info["mismatched_keys"] == []
    loaded_state_dict = loaded.state_dict()
    for key, expected in model.state_dict().items():
        assert torch.equal(loaded_state_dict[key], expected), key


def test_local_esmc_attention_uses_torch_sdpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = make_tiny_esmc(n_layers=1)
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    call_count = 0

    def tracked_sdpa(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original_sdpa(*args, **kwargs)

    monkeypatch.setattr(local_esmc.F, "scaled_dot_product_attention", tracked_sdpa)

    model(torch.tensor([[0, 4, 2]]))

    assert call_count == 1


def test_atom_attention_sdpa_receives_local_validity_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention = SWA3DRoPEAttention(d_model=8, n_heads=2, half_window=1).eval()
    atom_features = torch.randn(1, 4, 8)
    cos = torch.ones(1, 4, 2, dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    atom_mask = torch.tensor([[True, True, True, False]])
    captured_mask: torch.Tensor | None = None

    def tracked_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        nonlocal captured_mask
        mask = kwargs["attn_mask"]
        assert isinstance(mask, torch.Tensor)
        captured_mask = mask
        return torch.zeros_like(query)

    monkeypatch.setattr(
        local_attention.F,
        "scaled_dot_product_attention",
        tracked_sdpa,
    )

    output = attention(atom_features, (cos, sin, atom_mask))

    valid_key_windows = torch.nn.functional.pad(
        atom_mask,
        (1, 1),
        value=False,
    ).unfold(1, 3, 1)
    expected_mask = (
        atom_mask[:, None, :, None, None]
        & valid_key_windows[:, None, :, None, :]
    )
    assert output.shape == atom_features.shape
    assert torch.equal(captured_mask, expected_mask)


@pytest.mark.parametrize("half_window", [1, 8])
def test_windowed_sdpa_matches_dense_reference(half_window: int) -> None:
    torch.manual_seed(3)
    query = torch.randn(2, 2, 5, 4)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    atom_mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    token_indices = torch.arange(5)
    dense_mask = (
        atom_mask[:, None, :, None]
        & atom_mask[:, None, None, :]
        & (
            (token_indices[:, None] - token_indices[None, :]).abs()
            <= half_window
        )[None, None, :, :]
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=dense_mask,
        scale=0.5,
    )

    actual = local_attention._windowed_sdpa(
        query,
        key,
        value,
        atom_mask,
        half_window,
        0.5,
    )

    torch.testing.assert_close(actual, expected)


def test_atom_attention_window_isolates_distant_atoms() -> None:
    torch.manual_seed(7)
    attention = SWA3DRoPEAttention(d_model=8, n_heads=2, half_window=1).eval()
    atom_features = torch.randn(1, 4, 8)
    changed_features = atom_features.clone()
    changed_features[:, 3] += 100
    cos = torch.ones(1, 4, 2, dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    atom_mask = torch.ones(1, 4, dtype=torch.bool)

    original = attention(atom_features, (cos, sin, atom_mask))
    changed = attention(changed_features, (cos, sin, atom_mask))

    assert torch.equal(original[:, 0], changed[:, 0])

    masked_atom_features = atom_features.clone()
    masked_atom_features[:, 1] += 100
    atom_mask[:, 1] = False
    masked_original = attention(atom_features, (cos, sin, atom_mask))
    masked_changed = attention(masked_atom_features, (cos, sin, atom_mask))

    assert torch.equal(masked_original[:, 0], masked_changed[:, 0])


def test_local_esmc_reuses_rotary_cache_for_shorter_sequences() -> None:
    model = make_tiny_esmc(n_layers=1)

    model(torch.tensor([[0, 4, 5, 6, 7, 8, 2]]))
    output = model(torch.tensor([[0, 4, 2]]))

    assert output.last_hidden_state.shape == (1, 3, 16)


def test_load_esmc_uses_local_implementation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}
    backbone = torch.nn.Linear(2, 2)

    def fake_from_pretrained(cls, model_path):
        captured["path"] = model_path
        return backbone

    monkeypatch.setattr(
        ESMCModel,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )
    model = ESMFold2Model(
        ESMFold2Config(msa_encoder={"enabled": False}, type="release")
    )

    model.load_esmc("local-checkpoint", precision="fp32")

    assert captured == {"path": "local-checkpoint"}
    assert model._esmc is backbone
    assert not model._esmc.training
    assert all(not parameter.requires_grad for parameter in model._esmc.parameters())
