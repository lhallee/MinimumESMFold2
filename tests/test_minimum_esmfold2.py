import inspect

import pytest
import torch
from transformers.modeling_utils import PreTrainedModel

from minimum_esmfold2 import (
    ESMFold2Config,
    ESMFold2Model,
    modeling_esmfold2,
    prepare_protein_features,
    register_with_transformers,
)


def test_config_matches_fast_release_core_fields():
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


def test_prepare_protein_features_shapes_and_dtypes():
    features = prepare_protein_features("ACDX")

    assert features["token_index"].shape == (1, 4)
    assert features["ref_pos"].shape[-1] == 3
    assert features["ref_pos"].shape[1] % 32 == 0
    assert features["msa"].shape == (1, 1, 4)
    assert features["token_bonds"].shape == (1, 4, 4, 1)
    assert features["input_ids"].dtype == torch.int64
    assert features["atom_attention_mask"].dtype == torch.bool


def test_local_auto_registration():
    register_with_transformers()
    register_with_transformers()
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.for_model("esmfold2", type="release")
    assert isinstance(config, ESMFold2Config)
    assert AutoModel._model_mapping[type(config)] is ESMFold2Model


def test_model_instantiates_fast_config_without_msa_encoder():
    config = ESMFold2Config(msa_encoder={"enabled": False}, type="release")
    model = ESMFold2Model(config)

    assert model.msa_encoder is None
    assert len(model.folding_trunk.blocks) == 24


def test_model_rejects_external_msa_encoder_scope():
    config = ESMFold2Config(msa_encoder={"enabled": True}, type="release")

    with pytest.raises(ValueError, match="external MSA encoder"):
        ESMFold2Model(config)


def test_esmc_load_defaults_to_fp8():
    precision = inspect.signature(ESMFold2Model.load_esmc).parameters["precision"]

    assert precision.default == "fp8"


def test_from_pretrained_defaults_esmc_precision_to_fp8(monkeypatch):
    captured = {}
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
    if not torch.cuda.is_available() or not modeling_esmfold2.TE_AVAILABLE:
        return False
    return torch.cuda.get_device_capability(0) >= modeling_esmfold2._MIN_FP8_CUDA_CAPABILITY


@pytest.mark.skipif(
    _runtime_supports_fp8_esmc(),
    reason="this test covers non-FP8 runtime failure behavior",
)
def test_fp8_esmc_fails_fast_without_supported_runtime():
    config = ESMFold2Config(msa_encoder={"enabled": False}, type="release")
    model = ESMFold2Model(config)

    with pytest.raises(RuntimeError, match="ESMC FP8 inference requires"):
        model.load_esmc("unused", precision="fp8")
    assert model._esmc is None
