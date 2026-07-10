# minimum_esmfold2

Minimal Hugging Face-compatible implementation of the released
`biohub/ESMFold2-Fast` single-sequence path.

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

On Linux/CUDA with PyTorch flex attention available, atom-wise local attention
uses compiled flex attention by default. Other runtimes use PyTorch SDPA. The
pair-biased folding attention remains on the readable SDPA-style path because
the learned pair bias is an additive score term.

Reference parity tests are opt-in because they download released checkpoints:

```bash
RUN_ESMFOLD2_PARITY=1 HF_HUB_DISABLE_XET=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m pytest tests/test_official_parity.py -q

RUN_ESMFOLD2_PARITY=1 RUN_ESMFOLD2_FULL_ESMC=1 HF_HUB_DISABLE_XET=1 \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m pytest tests/test_official_parity.py::test_full_esmc_backed_infer_protein_parity -q
```
