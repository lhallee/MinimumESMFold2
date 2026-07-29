"""Feed-forward and transition layers used by ESMFold2."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .constants import DEFAULT_PAIR_CHUNK_SIZE
from .utils import _compute_swiglu_hidden_size

_VALID_BACKENDS = (None,)


class TransitionLayer(nn.Module):
    """SwiGLU transition: norm -> a_proj, b_proj -> silu(a)*b -> out_proj."""

    def __init__(self, d_model: int, n: int, eps: float = 1e-5) -> None:
        super().__init__()
        hidden = n * d_model  # d_hidden
        self.norm = nn.LayerNorm(d_model, eps=eps)
        self.a_proj = nn.Linear(d_model, hidden, bias=False)
        self.b_proj = nn.Linear(d_model, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., d_model)
        x = self.norm(x)  # (..., d_model)
        a = self.a_proj(x)  # (..., n * d_model)
        b = self.b_proj(x)  # (..., n * d_model)
        return self.out_proj(F.silu(a) * b)  # (..., d_model)


class AdaptiveLayerNorm(nn.Module):
    """Adaptive layer normalization (adaLN-Zero)."""

    def __init__(self, d_model: int, d_cond: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cond = d_cond
        self.eps = eps
        self.s_scale = nn.Parameter(torch.ones(d_cond))  # (d_cond,)
        self.s_gate = nn.Linear(d_cond, d_model, bias=True)
        self.s_shift = nn.Linear(d_cond, d_model, bias=False)

    def forward(self, a: Tensor, s: Tensor) -> Tensor:
        # a: (..., d_model); s: (..., d_cond)
        a_norm = F.layer_norm(
            a, (self.d_model,), None, None, self.eps
        )  # (..., d_model)
        s_norm = F.layer_norm(
            s, (self.d_cond,), self.s_scale, None, self.eps
        )  # (..., d_cond)
        return (
            torch.sigmoid(self.s_gate(s_norm)) * a_norm + self.s_shift(s_norm)
        )  # (..., d_model)


class FourierEmbedding(nn.Module):
    """Fourier embedding: cos(2*pi*(t*w + b))."""

    w: Tensor
    b: Tensor

    def __init__(self, c: int) -> None:
        super().__init__()
        self.c = c
        self.register_buffer("w", torch.randn(c))  # (c,)
        self.register_buffer("b", torch.randn(c))  # (c,)

    def forward(self, t_hat: Tensor) -> Tensor:
        # t_hat: (...); w, b: (c,)
        t = torch.as_tensor(
            t_hat, device=self.w.device, dtype=self.w.dtype
        ).reshape(-1)  # (n,)
        return torch.cos(
            2.0 * torch.pi * (t[:, None] * self.w[None, :] + self.b[None, :])
        )  # (n, c)


class SwiGLU(nn.Module):
    """SwiGLU with packed w12 and output w3."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)
        self.hidden_features = hidden_features

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., in_features)
        x12 = self.w12(x)  # (..., 2 * hidden_features)
        x1, x2 = x12.split(
            self.hidden_features, dim=-1
        )  # each (..., hidden_features)
        hidden = F.silu(x1) * x2  # (..., hidden_features)
        return self.w3(hidden)  # (..., out_features)


class SwiGLUMLP(SwiGLU):
    """SwiGLU MLP with packed weights, no bias."""

    def __init__(
        self, d_model: int, expansion_ratio: int = 4, bias: bool = False
    ) -> None:
        hidden = _compute_swiglu_hidden_size(d_model, expansion_ratio)
        super().__init__(
            in_features=d_model, hidden_features=hidden, out_features=d_model, bias=bias
        )


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN with rounded hidden size for hardware alignment."""

    def __init__(self, d_model: int, expansion_ratio: int = 2) -> None:
        super().__init__()
        hidden_size = (
            (expansion_ratio * (d_model // 3) * 2) + 255
        ) // 256 * 256  # d_hidden
        self.w_up = nn.Linear(d_model, 2 * hidden_size, bias=False)
        self.w_down = nn.Linear(hidden_size, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., d_model)
        x = x.to(self.w_up.weight.dtype)  # (..., d_model)
        x1, x2 = self.w_up(x).chunk(2, dim=-1)  # each (..., hidden_size)
        return self.w_down(F.silu(x1) * x2)  # (..., d_model)


class ConditionedTransitionBlock(nn.Module):
    """Conditioned SwiGLU transition with adaptive layer norm."""

    def __init__(
        self,
        d_model: int,
        d_cond: int | None = None,
        transition_multiplier: int = 2,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        d_cond = d_cond or d_model
        hidden = transition_multiplier * d_model  # d_hidden

        if use_conditioning:
            self.adaln = AdaptiveLayerNorm(d_model, d_cond, eps=1e-5)
            self.output_gate = nn.Linear(d_cond, d_model, bias=True)
            nn.init.zeros_(self.output_gate.weight)
            nn.init.constant_(self.output_gate.bias, -2.0)
        else:
            self.pre_norm = nn.LayerNorm(d_model, eps=1e-5)

        self.lin_swish = nn.Linear(d_model, 2 * hidden, bias=False)
        self.lin_out = nn.Linear(hidden, d_model, bias=False)

    def forward(self, a: Tensor, s: Tensor | None) -> Tensor:
        # a: (..., d_model); s: (..., d_cond) or None
        if s is not None:
            x = self.adaln(a, s)  # (..., d_model)
        else:
            x = self.pre_norm(a)  # (..., d_model)

        swish_a, swish_b = self.lin_swish(x).chunk(
            2, dim=-1
        )  # each (..., hidden)
        hidden = F.silu(swish_a) * swish_b  # (..., hidden)
        out = self.lin_out(hidden)  # (..., d_model)

        if s is not None:
            out = torch.sigmoid(self.output_gate(s)) * out  # (..., d_model)
        return out  # (..., d_model)


class Transition(nn.Module):
    """LayerNorm + SwiGLU feed-forward residual on the pair representation."""

    def __init__(self, d_model: int, expansion_ratio: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUMLP(d_model, expansion_ratio=expansion_ratio, bias=False)
        self._chunk_size: int | None = DEFAULT_PAIR_CHUNK_SIZE

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self._chunk_size = chunk_size

    def set_kernel_backend(self, backend: str | None) -> None:
        if backend not in _VALID_BACKENDS:
            raise ValueError(
                f"backend must be one of {_VALID_BACKENDS}, got {backend!r}"
            )

    def forward(self, x: Tensor) -> Tensor:
        # x: (b, l, l, d_model)
        if self._chunk_size is None or x.shape[1] <= self._chunk_size:
            return x + self.ffn(self.norm(x))  # (b, l, l, d_model)

        chunks: list[Tensor] = []  # each (b, l_chunk, l, d_model)
        for start in range(0, x.shape[1], self._chunk_size):
            end = min(start + self._chunk_size, x.shape[1])
            chunk = x[:, start:end]  # (b, l_chunk, l, d_model)
            chunks.append(
                chunk + self.ffn(self.norm(chunk))
            )  # (b, l_chunk, l, d_model)
        return torch.cat(chunks, dim=1)  # (b, l, l, d_model)

