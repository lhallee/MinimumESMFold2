# minimum_esmfold2

Minimal Hugging Face-compatible implementation of the released
`biohub/ESMFold2-Fast` single-sequence path.

The ESMC backbone is implemented locally with ordinary PyTorch layers and
`torch.nn.functional.scaled_dot_product_attention`. The `esm` git submodule is
reference material only and is not imported, installed, or copied into the
runtime image. This package uses stock Hugging Face Transformers for checkpoint
I/O and its `PreTrainedModel` interface.

```python
from minimum_esmfold2 import ESMFold2Model, prepare_protein_features

model = ESMFold2Model.from_pretrained(
    "biohub/ESMFold2-Fast",
    esmc_device="cuda",
    esmc_precision="fp8",
).eval()
features = prepare_protein_features("MSTNPKPQRKTKRNTNRRPQDVKFPGG")
```

The package intentionally does not implement DNA, RNA, ligands, external MSAs,
multichain pairing, training data pipelines, or fused inference kernels.
FP8 ESMC inference requires an FP8-capable Hopper/H100-class GPU and
TransformerEngine. Unsupported runtimes fail fast instead of falling back to
bf16.

Install the package and its test dependencies from the repository root:

```bash
python -m pip install -e ".[test]"
```

The local ESMC backbone and windowed atom attention use PyTorch SDPA. Folding
attention keeps its explicit score path for the learned additive pair bias.

Reference parity tests are opt-in because they download released checkpoints:

The parity-only environment must install the Biohub Transformers reference at
commit `3a8956fb4d4ea16b0ec8e71deef2c2909b6a5cbf`. Production installation uses
stock Transformers and does not require that fork.

```bash
RUN_ESMFOLD2_PARITY=1 HF_HUB_DISABLE_XET=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m pytest tests/test_official_parity.py -q

RUN_ESMFOLD2_PARITY=1 RUN_ESMFOLD2_FULL_ESMC=1 HF_HUB_DISABLE_XET=1 \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m pytest tests/test_official_parity.py::test_full_esmc_backed_infer_protein_parity -q
```
