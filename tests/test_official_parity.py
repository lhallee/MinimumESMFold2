import gc
import os

import pytest
import torch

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

REPO_ID = os.environ.get("ESMFOLD2_FAST_REPO", "biohub/ESMFold2-Fast")
CHECK_KEYS = (
    "distogram_logits",
    "sample_atom_coords",
    "plddt",
    "pae",
    "ptm",
    "iptm",
)


def _reference_classes():
    ref_config = pytest.importorskip(
        "transformers.models.esmfold2.configuration_esmfold2"
    ).ESMFold2Config
    ref_model = pytest.importorskip(
        "transformers.models.esmfold2.modeling_esmfold2"
    ).ESMFold2Model
    ref_features = pytest.importorskip(
        "transformers.models.esmfold2.protein_utils"
    ).prepare_protein_features
    return ref_config, ref_model, ref_features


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


def test_config_parity_with_official_fast_config():
    ref_config, _, _ = _reference_classes()

    minimal = ESMFold2Config.from_pretrained(REPO_ID).to_dict()
    reference = ref_config.from_pretrained(REPO_ID).to_dict()
    for transient_key in ("_name_or_path", "transformers_version"):
        minimal.pop(transient_key, None)
        reference.pop(transient_key, None)

    assert minimal == reference


def test_checkpoint_loads_with_official_state_dict_names_and_values():
    _, ref_model, _ = _reference_classes()

    minimal, min_info = ESMFold2Model.from_pretrained(
        REPO_ID,
        load_esmc=False,
        output_loading_info=True,
    )
    reference, ref_info = ref_model.from_pretrained(
        REPO_ID,
        load_esmc=False,
        output_loading_info=True,
    )

    for info in (min_info, ref_info):
        assert info["missing_keys"] == []
        assert info["unexpected_keys"] == []
        assert info["mismatched_keys"] == []

    min_state = minimal.state_dict()
    ref_state = reference.state_dict()
    assert set(min_state) == set(ref_state)
    for key in min_state:
        assert min_state[key].shape == ref_state[key].shape
        assert torch.equal(min_state[key], ref_state[key]), key


def test_feature_parity_with_official_protein_helper():
    _, _, ref_features = _reference_classes()
    cases = (
        "ACD",
        "AXZ",
        "ACDEFGHIKLMNPQRSTVWY",
        "MSTNPKPQRKTKRNTNRRPQDVKFPGGGQIVGGVYLLPRRGPRLGVRATRKTSERSQPRGRRQPIPKAR",
    )

    for sequence in cases:
        minimal = prepare_protein_features(sequence)
        reference = ref_features(sequence)
        assert set(minimal) == set(reference)
        for key in minimal:
            assert torch.equal(minimal[key], reference[key]), (sequence, key)


def test_forward_parity_with_official_model():
    _, ref_model, _ = _reference_classes()
    device = _deterministic_device()
    sequence = "ACDE"
    features = {k: v.to(device) for k, v in prepare_protein_features(sequence).items()}
    generator = torch.Generator(device=device).manual_seed(20260708)
    lm_hidden_states = torch.randn(
        (1, len(sequence), 81, 2560),
        generator=generator,
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    settings = (
        {"num_loops": 1, "num_sampling_steps": 2},
        {"num_sampling_steps": 4},
    )

    def run(model_cls, forward_kwargs):
        model = model_cls.from_pretrained(REPO_ID, load_esmc=False).to(device).eval()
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
        result = {key: output[key].detach().float().cpu() for key in CHECK_KEYS}
        del model, output
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    for forward_kwargs in settings:
        minimal = run(ESMFold2Model, forward_kwargs)
        reference = run(ref_model, forward_kwargs)
        for key in CHECK_KEYS:
            assert torch.allclose(minimal[key], reference[key], atol=1e-4, rtol=1e-4), (
                forward_kwargs,
                key,
                (minimal[key] - reference[key]).abs().max().item(),
            )


@pytest.mark.skipif(
    os.environ.get("RUN_ESMFOLD2_FULL_ESMC") != "1",
    reason="set RUN_ESMFOLD2_FULL_ESMC=1 to load ESMC-6B for end-to-end parity",
)
def test_full_esmc_backed_infer_protein_parity():
    if not _runtime_supports_fp8_esmc():
        pytest.skip("ESMC FP8 parity requires Hopper/H100-class GPU and transformer_engine")
    _, ref_model, _ = _reference_classes()
    device = _deterministic_device()
    sequence = "ACD"
    forward_kwargs = {
        "num_diffusion_samples": 1,
        "num_loops": 1,
        "num_sampling_steps": 2,
    }

    def run(model_cls):
        model = model_cls.from_pretrained(
            REPO_ID,
            load_esmc=False,
        ).to(device).eval()
        model.load_esmc(model.config.esmc_id, precision="fp8")
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(1234)
        with torch.inference_mode():
            output = model.infer_protein(sequence, **forward_kwargs)
        result = {key: output[key].detach().float().cpu() for key in CHECK_KEYS}
        del model, output
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    minimal = run(ESMFold2Model)
    reference = run(ref_model)
    for key in CHECK_KEYS:
        assert torch.allclose(minimal[key], reference[key], atol=1e-4, rtol=1e-4), (
            key,
            (minimal[key] - reference[key]).abs().max().item(),
        )


def test_hf_roundtrip_and_auto_model_registration(tmp_path):
    from transformers import AutoConfig, AutoModel

    model = ESMFold2Model.from_pretrained(REPO_ID, load_esmc=False).eval()
    model.save_pretrained(tmp_path)

    reloaded = ESMFold2Model.from_pretrained(tmp_path, load_esmc=False).eval()
    assert set(model.state_dict()) == set(reloaded.state_dict())
    for key in model.state_dict():
        assert torch.equal(model.state_dict()[key], reloaded.state_dict()[key]), key

    register_with_transformers()
    auto_config = AutoConfig.from_pretrained(tmp_path)
    auto_model = AutoModel.from_pretrained(tmp_path, load_esmc=False)
    assert isinstance(auto_config, ESMFold2Config)
    assert isinstance(auto_model, ESMFold2Model)


def test_infer_protein_as_pdb_smoke():
    device = _deterministic_device()
    sequence = "ACDE"
    model = ESMFold2Model.from_pretrained(REPO_ID, load_esmc=False).to(device).eval()
    generator = torch.Generator(device=device).manual_seed(20260708)
    lm_hidden_states = torch.randn(
        (1, len(sequence), 81, 2560),
        generator=generator,
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )

    pdb = model.infer_protein_as_pdb(
        sequence,
        lm_hidden_states=lm_hidden_states,
        num_diffusion_samples=1,
        num_loops=1,
        num_sampling_steps=2,
    )

    assert "ATOM" in pdb
