"""ESMC loading helpers for paper-style FP8 inference."""

from __future__ import annotations

import torch
import torch.nn as nn
from collections.abc import Iterator
from contextlib import contextmanager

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

    Call inside ``torch.no_grad()`` after loading the BF16 ESMC checkpoint. The
    plain local ESMC LayerNorm/QKV and LayerNorm/SwiGLU sequences are fused
    into ``te.LayerNormLinear`` and ``te.LayerNormMLP`` respectively. Remaining
    ``nn.Linear`` and existing TransformerEngine modules are converted in
    place as well.
    """
    if not TE_AVAILABLE:
        raise RuntimeError("transformer_engine is not available; cannot use fp8.")
    from transformer_engine.pytorch import quantized_model_init  # type: ignore[import]

    def _is_layernorm_linear(child: nn.Module) -> bool:
        return (
            isinstance(child, nn.Sequential)
            and len(child) == 2
            and isinstance(child[0], nn.LayerNorm)
            and isinstance(child[1], nn.Linear)
        )

    def _is_layernorm_swiglu(child: nn.Module) -> bool:
        return (
            isinstance(child, nn.Sequential)
            and len(child) == 4
            and isinstance(child[0], nn.LayerNorm)
            and isinstance(child[1], nn.Linear)
            and isinstance(child[3], nn.Linear)
            and child[1].out_features == 2 * child[3].in_features
        )

    def _replace_children(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            replacement: nn.Module | None = None
            if _is_layernorm_linear(child):
                layer_norm: nn.LayerNorm = child[0]  # type: ignore[index]
                linear: nn.Linear = child[1]  # type: ignore[index]
                module_state = {
                    "layer_norm_weight": layer_norm.weight.detach().clone(),
                    "layer_norm_bias": layer_norm.bias.detach().clone(),
                    "weight": linear.weight.detach().clone(),
                }
                device = linear.weight.device
                dtype = linear.weight.dtype
                setattr(parent, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    replacement = te.LayerNormLinear(  # type: ignore[union-attr]
                        linear.in_features,
                        linear.out_features,
                        bias=False,
                        params_dtype=dtype,
                    ).to(device)
                replacement.load_state_dict(module_state, strict=False)
            elif _is_layernorm_swiglu(child):
                layer_norm = child[0]  # type: ignore[index]
                fc1 = child[1]  # type: ignore[index]
                fc2 = child[3]  # type: ignore[index]
                module_state = {
                    "layer_norm_weight": layer_norm.weight.detach().clone(),
                    "layer_norm_bias": layer_norm.bias.detach().clone(),
                    "fc1_weight": fc1.weight.detach().clone(),
                    "fc2_weight": fc2.weight.detach().clone(),
                }
                device = fc1.weight.device
                dtype = fc1.weight.dtype
                setattr(parent, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    replacement = te.LayerNormMLP(  # type: ignore[union-attr]
                        hidden_size=fc1.in_features,
                        ffn_hidden_size=fc2.in_features,
                        bias=False,
                        activation="swiglu",
                        params_dtype=dtype,
                    ).to(device)
                replacement.load_state_dict(module_state, strict=False)
            elif isinstance(child, nn.Linear):
                in_features = child.in_features
                out_features = child.out_features
                has_bias = child.bias is not None
                device = child.weight.device
                dtype = child.weight.dtype
                weight = child.weight.data
                bias = child.bias.data if has_bias else None
                setattr(parent, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    replacement = te.Linear(  # type: ignore[union-attr]
                        in_features,
                        out_features,
                        bias=has_bias,
                        params_dtype=dtype,
                    ).to(device)
                replacement.weight.quantize_(  # type: ignore[attr-defined,operator]
                    weight
                )
                if has_bias:
                    assert bias is not None
                    replacement.bias.data.copy_(bias)  # type: ignore[union-attr]
                del weight, bias
            elif isinstance(child, te.Linear):  # type: ignore[union-attr]
                in_features = child.in_features
                out_features = child.out_features
                has_bias = child.bias is not None
                device = child.weight.device
                dtype = (
                    child.weight.dtype
                    if not hasattr(child.weight, "_data")
                    else torch.bfloat16
                )
                module_state = {
                    key: value.detach().clone()
                    for key, value in child.state_dict().items()
                }
                setattr(parent, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    replacement = te.Linear(  # type: ignore[union-attr]
                        in_features,
                        out_features,
                        bias=has_bias,
                        params_dtype=dtype,  # type: ignore[arg-type]
                    ).to(device)  # type: ignore[arg-type]
                replacement.load_state_dict(module_state, strict=False)
            elif (
                hasattr(te, "LayerNormLinear")
                and isinstance(  # type: ignore[union-attr]
                    child,
                    te.LayerNormLinear,  # type: ignore[union-attr]
                )
            ):
                module_state = {
                    key: value.detach().clone()
                    for key, value in child.state_dict().items()
                }
                hidden_size = child.in_features
                out_features = child.out_features
                has_bias = child.use_bias
                device = next(child.parameters()).device
                setattr(parent, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    replacement = te.LayerNormLinear(  # type: ignore[union-attr]
                        hidden_size,
                        out_features,
                        bias=has_bias,
                        params_dtype=torch.bfloat16,
                    ).to(device)
                replacement.load_state_dict(module_state, strict=False)
            elif (
                hasattr(te, "LayerNormMLP")
                and isinstance(  # type: ignore[union-attr]
                    child,
                    te.LayerNormMLP,  # type: ignore[union-attr]
                )
            ):
                module_state = {
                    key: value.detach().clone()
                    for key, value in child.state_dict().items()
                }
                fc1_weight: torch.Tensor = (
                    child.fc1_weight  # type: ignore[attr-defined]
                )
                hidden_size = int(fc1_weight.shape[1])
                ffn_hidden_size = int(fc1_weight.shape[0]) // 2
                has_bias = (
                    getattr(child, "fc1_bias", None) is not None
                    and child.fc1_bias is not None  # type: ignore[attr-defined]
                )
                device = fc1_weight.device
                setattr(parent, name, nn.Identity())
                del child
                torch.cuda.empty_cache()
                with quantized_model_init(enabled=True):
                    replacement = te.LayerNormMLP(  # type: ignore[union-attr]
                        hidden_size=hidden_size,
                        ffn_hidden_size=ffn_hidden_size,
                        bias=has_bias,
                        activation="swiglu",
                        params_dtype=torch.bfloat16,
                    ).to(device)  # type: ignore[arg-type]
                replacement.load_state_dict(module_state, strict=False)

            if replacement is not None:
                replacement.eval().requires_grad_(False)
                setattr(parent, name, replacement)
                torch.cuda.empty_cache()
            else:
                _replace_children(child)

    _replace_children(module)
    torch.cuda.empty_cache()


@contextmanager
def lm_precision_context(fp8: bool) -> Iterator[None]:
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
            with te.autocast(  # type: ignore[union-attr]
                enabled=True,
                recipe=fp8_recipe,
            ):
                yield
        else:
            yield
