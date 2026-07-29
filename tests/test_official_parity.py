import gc
import importlib
import os

import pytest
import torch
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple
from transformers import AutoConfig, AutoModel

from minimum_esmfold2 import (
    ESMFold2Config,
    ESMFold2Model,
    prepare_protein_features,
    register_with_transformers,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_ESMFOLD2_PARITY") != "1",
    reason="set RUN_ESMFOLD2_PARITY=1 to run checkpoint/reference parity tests",
)

ESMFOLD2_FAST_REPO_ID = os.environ.get(
    "ESMFOLD2_FAST_REPO",
    "biohub/ESMFold2-Fast",
)
PARITY_OUTPUT_KEYS = (
    "distogram_logits",
    "sample_atom_coords",
    "plddt",
    "pae",
    "ptm",
    "iptm",
)


class ReferenceImplementation(NamedTuple):
    config_class: type
    model_class: type
    prepare_features: Callable[[str], dict[str, torch.Tensor]]


def _load_reference_implementation() -> ReferenceImplementation:
    try:
        config_class = importlib.import_module(
            "transformers.models.esmfold2.configuration_esmfold2"
        ).ESMFold2Config
        model_class = importlib.import_module(
            "transformers.models.esmfold2.modeling_esmfold2"
        ).ESMFold2Model
        prepare_features = importlib.import_module(
            "transformers.models.esmfold2.protein_utils"
        ).prepare_protein_features
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Reference parity requires the pinned Biohub Transformers fork; "
            "the production package intentionally uses stock Transformers."
        ) from error
    return ReferenceImplementation(config_class, model_class, prepare_features)


def _make_lm_hidden_states(
    sequence_length: int,
    device: torch.device,
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(20260708)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return torch.randn(
        (1, sequence_length, 81, 2560),  # (b, l, 81 hidden-state snapshots, d)
        generator=generator,
        device=device,
        dtype=dtype,
    )


def _assert_clean_loading_info(loading_info: Mapping[str, list[str]]) -> None:
    assert loading_info["missing_keys"] == []
    assert loading_info["unexpected_keys"] == []
    assert loading_info["mismatched_keys"] == []


def _assert_matching_state_dicts(
    local_state_dict: Mapping[str, torch.Tensor],
    reference_state_dict: Mapping[str, torch.Tensor],
) -> None:
    assert set(local_state_dict) == set(reference_state_dict)
    for key, local_parameter in local_state_dict.items():
        reference_parameter = reference_state_dict[key]
        assert local_parameter.shape == reference_parameter.shape
        assert torch.equal(local_parameter, reference_parameter), key


def _deterministic_device() -> torch.device:
    if torch.cuda.is_available():
        if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            pytest.skip(
                "set CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts for "
                "deterministic CUDA parity"
            )
        torch.use_deterministic_algorithms(True)
        return torch.device("cuda")
    return torch.device("cpu")


def _runtime_supports_fp8_esmc() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import transformer_engine  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.get_device_capability(0) >= (9, 0)


def test_config_parity_with_official_fast_config() -> None:
    reference_implementation = _load_reference_implementation()

    local_config = ESMFold2Config.from_pretrained(ESMFOLD2_FAST_REPO_ID).to_dict()
    reference_config = reference_implementation.config_class.from_pretrained(
        ESMFOLD2_FAST_REPO_ID
    ).to_dict()
    for transient_key in ("_name_or_path", "transformers_version"):
        local_config.pop(transient_key, None)
        reference_config.pop(transient_key, None)

    assert local_config == reference_config


def test_checkpoint_loads_with_official_state_dict_names_and_values() -> None:
    reference_implementation = _load_reference_implementation()

    local_model, local_loading_info = ESMFold2Model.from_pretrained(
        ESMFOLD2_FAST_REPO_ID,
        load_esmc=False,
        output_loading_info=True,
    )
    reference_model, reference_loading_info = (
        reference_implementation.model_class.from_pretrained(
            ESMFOLD2_FAST_REPO_ID,
            load_esmc=False,
            output_loading_info=True,
        )
    )

    _assert_clean_loading_info(local_loading_info)
    _assert_clean_loading_info(reference_loading_info)
    _assert_matching_state_dicts(
        local_model.state_dict(),
        reference_model.state_dict(),
    )


def test_feature_parity_with_official_protein_helper() -> None:
    reference_implementation = _load_reference_implementation()
    sequences = (
        "ACD",
        "AXZ",
        "ACDEFGHIKLMNPQRSTVWY",
        "MSTNPKPQRKTKRNTNRRPQDVKFPGGGQIVGGVYLLPRRGPRLGVRATRKTSERSQPRGRRQPIPKAR",
    )

    for sequence in sequences:
        local_features = prepare_protein_features(sequence)
        reference_features = reference_implementation.prepare_features(sequence)
        assert set(local_features) == set(reference_features)
        for key, local_feature in local_features.items():
            assert torch.equal(local_feature, reference_features[key]), (sequence, key)


def test_forward_parity_with_official_model() -> None:
    reference_implementation = _load_reference_implementation()
    device = _deterministic_device()
    sequence = "ACDE"
    features = {
        key: value.to(device)
        for key, value in prepare_protein_features(sequence).items()
    }
    lm_hidden_states = _make_lm_hidden_states(len(sequence), device)
    settings = (
        {"num_loops": 1, "num_sampling_steps": 2},
        {"num_sampling_steps": 4},
    )

    def run_forward(
        model_class: type,
        forward_kwargs: dict[str, int],
    ) -> dict[str, torch.Tensor]:
        model = model_class.from_pretrained(
            ESMFOLD2_FAST_REPO_ID,
            load_esmc=False,
        ).to(device).eval()
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(1234)
        with torch.inference_mode():
            output = model(
                **features,
                lm_hidden_states=lm_hidden_states,
                num_diffusion_samples=1,
                **forward_kwargs,
            )
        cpu_outputs = {
            key: output[key].detach().float().cpu()
            for key in PARITY_OUTPUT_KEYS
        }
        del model, output
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return cpu_outputs

    for forward_kwargs in settings:
        local_outputs = run_forward(ESMFold2Model, forward_kwargs)
        reference_outputs = run_forward(
            reference_implementation.model_class,
            forward_kwargs,
        )
        for key in PARITY_OUTPUT_KEYS:
            assert torch.allclose(
                local_outputs[key],
                reference_outputs[key],
                atol=1e-4,
                rtol=1e-4,
            ), (
                forward_kwargs,
                key,
                (local_outputs[key] - reference_outputs[key]).abs().max().item(),
            )


@pytest.mark.skipif(
    os.environ.get("RUN_ESMFOLD2_FULL_ESMC") != "1",
    reason="set RUN_ESMFOLD2_FULL_ESMC=1 to load ESMC-6B for end-to-end parity",
)
def test_full_esmc_backed_infer_protein_parity() -> None:
    if not _runtime_supports_fp8_esmc():
        pytest.skip(
            "ESMC FP8 parity requires Hopper/H100-class GPU and transformer_engine"
        )
    reference_implementation = _load_reference_implementation()
    device = _deterministic_device()
    sequence = "ACD"
    forward_kwargs = {
        "num_diffusion_samples": 1,
        "num_loops": 1,
        "num_sampling_steps": 2,
    }

    def run_end_to_end(model_class: type) -> dict[str, torch.Tensor]:
        model = model_class.from_pretrained(
            ESMFOLD2_FAST_REPO_ID,
            load_esmc=False,
        ).to(device).eval()
        model.load_esmc(model.config.esmc_id, precision="fp8")
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(1234)
        with torch.inference_mode():
            output = model.infer_protein(sequence, **forward_kwargs)
        cpu_outputs = {
            key: output[key].detach().float().cpu()
            for key in PARITY_OUTPUT_KEYS
        }
        del model, output
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return cpu_outputs

    local_outputs = run_end_to_end(ESMFold2Model)
    reference_outputs = run_end_to_end(reference_implementation.model_class)
    for key in PARITY_OUTPUT_KEYS:
        assert torch.allclose(
            local_outputs[key],
            reference_outputs[key],
            atol=1e-4,
            rtol=1e-4,
        ), (
            key,
            (local_outputs[key] - reference_outputs[key]).abs().max().item(),
        )


def test_hf_roundtrip_and_auto_model_registration(tmp_path: Path) -> None:
    model = ESMFold2Model.from_pretrained(
        ESMFOLD2_FAST_REPO_ID,
        load_esmc=False,
    ).eval()
    model.save_pretrained(tmp_path)

    reloaded = ESMFold2Model.from_pretrained(tmp_path, load_esmc=False).eval()
    _assert_matching_state_dicts(model.state_dict(), reloaded.state_dict())

    register_with_transformers()
    auto_config = AutoConfig.from_pretrained(tmp_path)
    auto_model = AutoModel.from_pretrained(tmp_path, load_esmc=False)
    assert isinstance(auto_config, ESMFold2Config)
    assert isinstance(auto_model, ESMFold2Model)


def test_infer_protein_as_pdb_smoke() -> None:
    device = _deterministic_device()
    sequence = "ACDE"
    model = ESMFold2Model.from_pretrained(
        ESMFOLD2_FAST_REPO_ID,
        load_esmc=False,
    ).to(device).eval()
    lm_hidden_states = _make_lm_hidden_states(len(sequence), device)

    pdb = model.infer_protein_as_pdb(
        sequence,
        lm_hidden_states=lm_hidden_states,
        num_diffusion_samples=1,
        num_loops=1,
        num_sampling_steps=2,
    )

    assert "ATOM" in pdb
