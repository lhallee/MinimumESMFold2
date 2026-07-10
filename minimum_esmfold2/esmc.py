"""ESMC loading helpers for paper-style FP8 inference."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn

try:
    import transformer_engine.pytorch as te  # type: ignore[import]
    from transformer_engine.common.recipe import (  # type: ignore[import]
        DelayedScaling,
        Format,
    )

    TE_AVAILABLE = True
except ImportError:
    te = None  # type: ignore[assignment]
    DelayedScaling = None  # type: ignore[assignment]
    Format = None  # type: ignore[assignment]
    TE_AVAILABLE = False

_MIN_FP8_CUDA_CAPABILITY = (9, 0)


def _cuda_device_label(device: torch.device) -> str:
    if device.type != "cuda":
        return str(device)
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return f"{torch.cuda.get_device_name(device_index)} (cuda:{device_index})"


def validate_esmc_fp8_runtime(device: torch.device) -> None:
    """Fail before loading ESMC if paper-style FP8 inference is unavailable."""
    if device.type != "cuda":
        raise RuntimeError(
            "ESMC FP8 inference requires loading the model on a CUDA device. "
            "Pass esmc_device='cuda' to from_pretrained, or move the model to "
            "CUDA and call load_esmc(..., precision='fp8')."
        )
    if not TE_AVAILABLE:
        raise RuntimeError(
            "ESMC FP8 inference requires transformer_engine. Install "
            "transformer-engine[pytorch] on FP8-capable hardware."
        )
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device_index)
    if capability < _MIN_FP8_CUDA_CAPABILITY:
        raise RuntimeError(
            "ESMC FP8 inference requires an FP8-capable Hopper/H100-class CUDA "
            f"GPU. Current device is {_cuda_device_label(device)} with compute "
            f"capability {capability[0]}.{capability[1]}."
        )


def convert_te_modules_to_fp8_inplace(module: nn.Module) -> None:
    """Re-init each TE module through ``quantized_model_init`` for FP8 weights.

    Call inside ``torch.no_grad()`` after loading the BF16 ESMC checkpoint. This
    covers ``nn.Linear``, ``te.Linear``, ``te.LayerNormLinear``, and
    ``te.LayerNormMLP``.
    """
    if not TE_AVAILABLE:
        raise RuntimeError("transformer_engine is not available; cannot use fp8.")
    from transformer_engine.pytorch import quantized_model_init  # type: ignore[import]

    def _walk(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            replaced = False
            if isinstance(child, nn.Linear):
                in_f, out_f = child.in_features, child.out_features
                has_bias = child.bias is not None
                device = child.weight.device
                dtype = child.weight.dtype
                w = child.weight.data
                b = child.bias.data if has_bias else None
                setattr(mod, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    new_mod = te.Linear(  # type: ignore[union-attr]
                        in_f, out_f, bias=has_bias, params_dtype=dtype
                    ).to(device)
                new_mod.weight.quantize_(w)  # type: ignore[attr-defined,operator]
                if has_bias:
                    assert b is not None
                    new_mod.bias.data.copy_(b)  # type: ignore[union-attr]
                del w, b
                replaced = True
            elif isinstance(child, te.Linear):  # type: ignore[union-attr]
                in_f, out_f = child.in_features, child.out_features
                has_bias = child.bias is not None
                device = child.weight.device
                dtype = (
                    child.weight.dtype
                    if not hasattr(child.weight, "_data")
                    else torch.bfloat16
                )
                state = {k: v.detach().clone() for k, v in child.state_dict().items()}
                setattr(mod, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    new_mod = te.Linear(  # type: ignore[union-attr]
                        in_f,
                        out_f,
                        bias=has_bias,
                        params_dtype=dtype,  # type: ignore[arg-type]
                    ).to(device)  # type: ignore[arg-type]
                new_mod.load_state_dict(state, strict=False)
                replaced = True
            elif hasattr(te, "LayerNormLinear") and isinstance(  # type: ignore[union-attr]
                child, te.LayerNormLinear  # type: ignore[union-attr]
            ):
                state = {k: v.detach().clone() for k, v in child.state_dict().items()}
                hidden_size = child.in_features
                out_features = child.out_features
                has_bias = child.use_bias
                device = next(child.parameters()).device
                setattr(mod, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    new_mod = te.LayerNormLinear(  # type: ignore[union-attr]
                        hidden_size,
                        out_features,
                        bias=has_bias,
                        params_dtype=torch.bfloat16,
                    ).to(device)
                new_mod.load_state_dict(state, strict=False)
                replaced = True
            elif hasattr(te, "LayerNormMLP") and isinstance(  # type: ignore[union-attr]
                child, te.LayerNormMLP  # type: ignore[union-attr]
            ):
                state = {k: v.detach().clone() for k, v in child.state_dict().items()}
                fc1_weight: torch.Tensor = child.fc1_weight  # type: ignore[attr-defined]
                hidden_size = int(fc1_weight.shape[1])
                ffn_hidden_size = int(fc1_weight.shape[0]) // 2
                has_bias = (
                    getattr(child, "fc1_bias", None) is not None
                    and child.fc1_bias is not None  # type: ignore[attr-defined]
                )
                device = fc1_weight.device
                setattr(mod, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    new_mod = te.LayerNormMLP(  # type: ignore[union-attr]
                        hidden_size=hidden_size,
                        ffn_hidden_size=ffn_hidden_size,
                        bias=has_bias,
                        activation="swiglu",
                        params_dtype=torch.bfloat16,
                    ).to(device)  # type: ignore[arg-type]
                new_mod.load_state_dict(state, strict=False)
                replaced = True

            if replaced:
                new_mod.eval().requires_grad_(False)
                setattr(mod, name, new_mod)
                torch.cuda.empty_cache()
            else:
                _walk(child)

    _walk(module)
    torch.cuda.empty_cache()


@contextmanager
def lm_precision_context(fp8: bool):
    """Use BF16 LM activations, with TE FP8 autocast when requested.

    ``te.autocast`` keeps ``te.Linear`` outputs in BF16 instead of the FP32
    default, which avoids a large hidden-state cache during ESMC inference.
    """
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if fp8 and TE_AVAILABLE:
            fp8_recipe = DelayedScaling(  # type: ignore[misc]
                fp8_format=Format.HYBRID,  # type: ignore[union-attr]
                amax_history_len=1,
                amax_compute_algo="most_recent",
            )
            with te.autocast(enabled=True, recipe=fp8_recipe):  # type: ignore[union-attr]
                yield
        else:
            yield
