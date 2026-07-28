"""Attention backend helpers for the minimal runtime.

Atom attention uses PyTorch scaled dot-product attention with a symmetric local
window and an explicit atom-validity mask. Pair-biased folding attention keeps
its explicit score path because the learned pair bias is additive.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .feedforward import AdaptiveLayerNorm, SwiGLUFFN

AtomAttentionParams = tuple[Tensor, Tensor, Tensor]
AtomEncoderCache = dict[str, Tensor | AtomAttentionParams | int]
InferenceCache = dict[str, Tensor | AtomEncoderCache]


def _windowed_sdpa(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    atom_mask: Tensor,
    half_window: int,
    scale: float,
) -> Tensor:
    """Apply atom attention without materializing full attention scores."""
    # query, key, value: (b, h, a, d_head); atom_mask: (b, a)
    n_atoms = query.shape[-2]
    valid_atoms = atom_mask.bool()
    if half_window >= n_atoms - 1:
        full_mask = (
            valid_atoms[:, None, :, None] & valid_atoms[:, None, None, :]
        )  # (b, 1, a, a)
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=full_mask,
            scale=scale,
        )

    window_size = 2 * half_window + 1
    # (b, h, a, d_head) -> (b, h, a, window, d_head)
    key_windows = F.pad(key, (0, 0, half_window, half_window)).unfold(
        2, window_size, 1
    ).movedim(-1, -2)
    value_windows = F.pad(value, (0, 0, half_window, half_window)).unfold(
        2, window_size, 1
    ).movedim(-1, -2)
    valid_key_windows = F.pad(
        valid_atoms,
        (half_window, half_window),
        value=False,
    ).unfold(1, window_size, 1)  # (b, a, window)
    window_mask = (
        valid_atoms[:, None, :, None, None]
        & valid_key_windows[:, None, :, None, :]
    )  # (b, 1, a, 1, window)
    return F.scaled_dot_product_attention(
        query.unsqueeze(-2),
        key_windows,
        value_windows,
        attn_mask=window_mask,
        scale=scale,
    ).squeeze(-2)


_VALID_BACKENDS = (None,)


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb_3d(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply RoPE with batch-dependent cos/sin.

    Args:
        x: ``(b, l, h, d_h)``.
        cos: ``(b, l, d_h / 2)``.
        sin: ``(b, l, d_h / 2)``.
    """
    ro_dim = cos.shape[-1] * 2
    cos = cos.unsqueeze(2).repeat(1, 1, 1, 2)
    sin = sin.unsqueeze(2).repeat(1, 1, 1, 2)
    return torch.cat(
        [x[..., :ro_dim] * cos + _rotate_half(x[..., :ro_dim]) * sin, x[..., ro_dim:]],
        dim=-1,
    )


@torch.compiler.disable
def build_3d_rope(
    ref_pos: Tensor,
    ref_space_uid: Tensor,
    head_dim: int,
    n_spatial_per_axis: int = 4,
    n_uid_pairs: int = 2,
    spatial_base_freq: float = 10000.0,
    uid_base_freq: float = 10.0,
) -> tuple[Tensor, Tensor]:
    """Build ``(b, n, d_h / 2)`` 3D and reference-UID RoPE factors."""
    device = ref_pos.device
    batch_size, n_atoms = ref_pos.shape[:2]
    half_dim = head_dim // 2
    n_spatial_total = 3 * n_spatial_per_axis

    spatial_inv_freq = 1.0 / (
        spatial_base_freq
        ** (
            torch.arange(0, n_spatial_per_axis, dtype=torch.float32, device=device)
            / n_spatial_per_axis
        )
    )
    uid_inv_freq = 1.0 / (
        uid_base_freq
        ** (
            torch.arange(0, n_uid_pairs, dtype=torch.float32, device=device)
            / n_uid_pairs
        )
    )

    positions_f32 = ref_pos.float()
    spatial_freqs = torch.einsum("bna,k->bnak", positions_f32, spatial_inv_freq)
    spatial_freqs = spatial_freqs.reshape(batch_size, n_atoms, n_spatial_total)

    reference_uids_f32 = ref_space_uid.float()
    uid_freqs = torch.einsum("bn,k->bnk", reference_uids_f32, uid_inv_freq)

    n_active = n_spatial_total + n_uid_pairs
    freqs = torch.cat([spatial_freqs, uid_freqs], dim=-1)

    if n_active < half_dim:
        padding = torch.zeros(
            batch_size,
            n_atoms,
            half_dim - n_active,
            device=device,
            dtype=torch.float32,
        )
        freqs = torch.cat([freqs, padding], dim=-1)

    cos = freqs.cos().to(torch.bfloat16)
    sin = freqs.sin().to(torch.bfloat16)
    return cos, sin


def qk_norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),)).to(x.dtype)


class SWA3DRoPEAttention(nn.Module):
    """Gated atom self-attention with 3D RoPE."""

    def __init__(self, d_model: int, n_heads: int, half_window: int = 64) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.half_window = half_window

        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, attention_params: AtomAttentionParams) -> Tensor:
        # x: (b, n, d_atom)
        batch_size, n_atoms = x.shape[:2]
        cos, sin, atom_mask = attention_params
        residual_input = x
        qkv = self.Wqkv(x)
        qkv = qkv.view(
            batch_size, n_atoms, 3, self.n_heads, self.head_dim
        ).permute(2, 0, 1, 3, 4)
        q, k, v = qkv.unbind(0)
        q, k = qk_norm(q), qk_norm(k)

        q = apply_rotary_emb_3d(q, cos, sin)
        k = apply_rotary_emb_3d(k, cos, sin)

        input_dtype = q.dtype
        if q.dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()

        queries_by_head = q.transpose(1, 2)
        keys_by_head = k.transpose(1, 2)
        values_by_head = v.transpose(1, 2)
        atom_updates = _windowed_sdpa(
            queries_by_head,
            keys_by_head,
            values_by_head,
            atom_mask,
            self.half_window,
            self.scale,
        ).transpose(1, 2)

        atom_updates = atom_updates.to(input_dtype).reshape(  # type: ignore[union-attr]
            batch_size, n_atoms, -1
        )
        atom_updates = atom_updates * torch.sigmoid(self.gate_proj(residual_input))
        return self.out_proj(atom_updates)


def _rms_adaln_raw(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    return F.rms_norm(x, (x.shape[-1],)) * (1 + scale) + shift


def _gated_residual_raw(x: Tensor, gate: Tensor, y: Tensor) -> Tensor:
    return x + gate * y


class SWAAtomBlock(nn.Module):
    """Adaptive RMS normalization, atom attention, and a SwiGLU transition."""

    def __init__(
        self,
        d_atom: int,
        n_heads: int,
        half_window: int = 64,
        expansion_ratio: int = 2,
        use_compile_fusions: bool = False,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)
        self.ffn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)

        adaln_linear = nn.Linear(d_atom, 6 * d_atom, bias=False)
        nn.init.zeros_(adaln_linear.weight)
        # Preserve the Sequential index used by checkpoint keys.
        self.adaln_modulation = nn.Sequential(nn.SiLU(), adaln_linear)

        self.attn = SWA3DRoPEAttention(d_atom, n_heads, half_window=half_window)
        self.ffn = SwiGLUFFN(d_atom, expansion_ratio)

        self._rms_adaln = (
            torch.compile(_rms_adaln_raw) if use_compile_fusions else _rms_adaln_raw
        )
        self._gated_residual = (
            torch.compile(_gated_residual_raw)
            if use_compile_fusions
            else _gated_residual_raw
        )

    def forward(
        self,
        x: Tensor,
        c_l: Tensor,
        attention_params: AtomAttentionParams,
    ) -> Tensor:
        # x: (b, n, d_atom); c_l: (b, n, d_atom) or (b, d_atom)
        modulation = self.adaln_modulation(c_l)
        if modulation.dim() == 2:
            modulation = modulation.unsqueeze(1)
        (
            attention_shift,
            attention_scale,
            attention_gate,
            ffn_shift,
            ffn_scale,
            ffn_gate,
        ) = modulation.chunk(6, dim=-1)

        attn_input = self._rms_adaln(x, attention_scale, attention_shift)
        attn_out = self.attn(attn_input, attention_params)
        x = self._gated_residual(x, attention_gate, attn_out)

        ffn_input = self._rms_adaln(x, ffn_scale, ffn_shift)
        ffn_out = self.ffn(ffn_input)
        x = self._gated_residual(x, ffn_gate, ffn_out)
        return x


class SWAAtomTransformer(nn.Module):
    """Stack atom-attention blocks with shared RoPE parameters."""

    def __init__(
        self,
        d_atom: int = 128,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
    ) -> None:
        super().__init__()
        self.swa_window_size = swa_window_size
        self.head_dim = d_atom // n_heads
        self.spatial_rope_base_frequency = spatial_rope_base_frequency
        self.n_spatial_rope_pairs_per_axis = n_spatial_rope_pairs_per_axis
        self.n_uid_rope_pairs = n_uid_rope_pairs
        self.uid_rope_base_frequency = uid_rope_base_frequency

        self.blocks = nn.ModuleList(
            [
                SWAAtomBlock(
                    d_atom=d_atom,
                    n_heads=n_heads,
                    half_window=swa_window_size // 2,
                    expansion_ratio=expansion_ratio,
                )
                for _ in range(n_blocks)
            ]
        )

    def _build_3d_rope(
        self, ref_pos: Tensor, ref_space_uid: Tensor
    ) -> tuple[Tensor, Tensor]:
        return build_3d_rope(
            ref_pos=ref_pos,
            ref_space_uid=ref_space_uid,
            head_dim=self.head_dim,
            n_spatial_per_axis=self.n_spatial_rope_pairs_per_axis,
            n_uid_pairs=self.n_uid_rope_pairs,
            spatial_base_freq=self.spatial_rope_base_frequency,
            uid_base_freq=self.uid_rope_base_frequency,
        )

    def forward(
        self,
        q_l: Tensor,
        c_l: Tensor,
        attention_params: AtomAttentionParams,
        return_intermediates: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        # q_l, c_l: (b, n, d_atom)
        intermediates: list[Tensor] = []
        for block in self.blocks:
            q_l = block(q_l, c_l, attention_params)
            if return_intermediates:
                intermediates.append(q_l)
        if return_intermediates:
            return q_l, intermediates
        return q_l


class AttentionPairBias(nn.Module):
    """Gated multi-head attention with pair bias conditioning."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        d_cond: int | None = None,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5
        d_cond = d_cond or d_model

        if use_conditioning:
            self.adaln = AdaptiveLayerNorm(d_model, d_cond, eps=1e-5)
            self.out_gate = nn.Linear(d_cond, d_model, bias=True)
            nn.init.zeros_(self.out_gate.weight)
            nn.init.constant_(self.out_gate.bias, -2.0)
        else:
            self.pre_norm = nn.LayerNorm(d_model, eps=1e-5)

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if d_pair > 0:
            self.pair_norm = nn.LayerNorm(d_pair, eps=1e-5)
            self.pair_bias_proj = nn.Linear(d_pair, num_heads, bias=False)

    def set_kernel_backend(self, backend: str | None) -> None:
        if backend not in _VALID_BACKENDS:
            raise ValueError(
                f"backend must be one of {_VALID_BACKENDS}, got {backend!r}"
            )

    def _is_zero_beta(self, beta: Tensor | float) -> bool:
        if isinstance(beta, (int, float)):
            return beta == 0.0
        return bool((beta == 0).all())

    def forward(
        self,
        a: Tensor,
        s: Tensor | None,
        z: Tensor,
        beta: Tensor | float = 0.0,
        attention_mask: Tensor | None = None,
        num_diffusion_samples: int = 1,
    ) -> Tensor:
        # a: (b, n, d_model); z: (b, n, n, d_pair) or (b, n, n)
        batch_size, n_queries, d_model = a.shape

        if s is not None:
            normalized_a = self.adaln(a, s)
        else:
            normalized_a = self.pre_norm(a)

        n_keys = normalized_a.shape[1]
        q = self.q_proj(normalized_a).view(
            batch_size, n_queries, self.num_heads, self.head_dim
        )
        kv = self.kv_proj(normalized_a)
        k, v = kv.chunk(2, dim=-1)
        k = k.view(batch_size, n_keys, self.num_heads, self.head_dim)
        v = v.view(batch_size, n_keys, self.num_heads, self.head_dim)

        if z.dim() == 4 and z.shape[0] != batch_size and num_diffusion_samples > 1:
            z = z.repeat_interleave(num_diffusion_samples, dim=0)
        if (
            attention_mask is not None
            and attention_mask.shape[0] != batch_size
            and num_diffusion_samples > 1
        ):
            attention_mask = attention_mask.repeat_interleave(
                num_diffusion_samples, dim=0
            )

        gate = torch.sigmoid(self.g_proj(normalized_a)).view(
            batch_size, n_queries, self.num_heads, self.head_dim
        )

        attention_logits = (
            torch.einsum("... i h d, ... j h d -> ... i j h", q, k) * self.scale
        )

        if z.dim() == 4:
            pair_bias = self.pair_bias_proj(self.pair_norm(z))
        else:
            pair_bias = z.unsqueeze(-1)
        attention_logits = attention_logits + pair_bias.to(
            dtype=attention_logits.dtype
        )

        if attention_mask is not None:
            min_val = torch.finfo(attention_logits.dtype).min
            mask_bias = torch.where(
                attention_mask.bool()[:, None, :, None], 0.0, min_val
            )
            attention_logits = attention_logits + mask_bias.to(
                dtype=attention_logits.dtype
            )

        attention_weights = torch.softmax(attention_logits, dim=-2).to(dtype=v.dtype)
        context = torch.einsum(
            "... i j h, ... j h d -> ... i h d", attention_weights, v
        )
        context = gate * context
        output = self.out_proj(context.reshape(batch_size, n_queries, d_model))

        if s is not None:
            output = torch.sigmoid(self.out_gate(s)) * output
        return output

