# Copyright 2026 Biohub. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Minimal ESMC encoder used by ESMFold2.

This intentionally implements only the bare encoder and hidden-state API that
ESMFold2 needs. Tokenization, language-model heads, classifiers, generation,
SAEs, and training helpers remain outside this package's scope.

The module follows the Apache-2.0 ESMC implementations in Biohub's ``esm`` and
``transformers`` repositories while keeping the released checkpoint's state
dict layout.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections.abc import Callable
from dataclasses import dataclass
from os import PathLike
from typing import Any

from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_outputs import ModelOutput
from transformers.modeling_utils import PreTrainedModel


class ESMCConfig(PretrainedConfig):
    """Configuration for the released ESMC encoder checkpoints."""

    model_type = "esmc"

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 2560,
        n_heads: int = 40,
        n_layers: int = 80,
        pad_token_id: int = 1,
        mask_token_id: int = 32,
        initializer_range: float = 0.02,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            pad_token_id=pad_token_id,
            mask_token_id=mask_token_id,
            **kwargs,
        )
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.initializer_range = initializer_range
        self.tie_word_embeddings = False


@dataclass
class ESMCOutput(ModelOutput):
    """Output of the minimal ESMC encoder."""

    last_hidden_state: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    # x: (..., d) -> x1, x2: (..., d / 2) -> (..., d)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Pure-PyTorch rotary embeddings with an FP32 frequency cache."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        self._seq_len_cached = 0
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None
        self.reset_parameters()

    def reset_parameters(self, device: torch.device | str | None = None) -> None:
        # inv_freq: (head_dim / 2,)
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
                / self.dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> RotaryEmbedding:
        if self.inv_freq.is_meta:
            self.reset_parameters(device="cpu")
        applied_module = super()._apply(fn, recurse=recurse)
        self.reset_parameters(device=self.inv_freq.device)
        self._seq_len_cached = 0
        self._cos_cached = None
        self._sin_cached = None
        return applied_module

    def _update_cache(
        self,
        sequence_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if self.inv_freq.is_meta:
            self.reset_parameters(device=device)
        if (
            sequence_length <= self._seq_len_cached
            and self._cos_cached is not None
            and self._cos_cached.device == device
            and self._cos_cached.dtype == dtype
            and not (self.training and self._cos_cached.is_inference())
        ):
            return

        # positions: (l,), inv_freq: (d / 2,) -> frequencies: (l, d / 2)
        positions = torch.arange(sequence_length, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inv_freq.float())
        self._cos_cached = frequencies.cos().to(dtype)
        self._sin_cached = frequencies.sin().to(dtype)
        self._seq_len_cached = sequence_length

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # query, key: (b, l, h, d)
        self._update_cache(query.shape[1], query.device, query.dtype)
        assert self._cos_cached is not None and self._sin_cached is not None
        # cos_cache, sin_cache: (l, d / 2)
        cos_cache = self._cos_cached[: query.shape[1]]
        sin_cache = self._sin_cached[: query.shape[1]]
        # cos, sin: (1, l, 1, d)
        cos = torch.cat((cos_cache, cos_cache), dim=-1)[None, :, None, :]
        sin = torch.cat((sin_cache, sin_cache), dim=-1)[None, :, None, :]
        return (
            query * cos + _rotate_half(query) * sin,
            key * cos + _rotate_half(key) * sin,
        )


class SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., 2 * d_ff) -> x1, x2: (..., d_ff)
        x1, x2 = x.chunk(2, dim=-1)
        return F.silu(x1) * x2


def _make_ffn(d_model: int) -> nn.Sequential:
    hidden_dim = int((((8 / 3) * d_model) + 255) // 256 * 256)
    return nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Linear(d_model, 2 * hidden_dim, bias=False),
        SwiGLU(),
        nn.Linear(hidden_dim, d_model, bias=False),
    )


class MultiHeadAttention(nn.Module):
    """ESMC self-attention with QK LayerNorm and rotary embeddings."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.layernorm_qkv = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 3 * d_model, bias=False),
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_ln = nn.LayerNorm(d_model, bias=False)
        self.k_ln = nn.LayerNorm(d_model, bias=False)
        self.rotary = RotaryEmbedding(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None,
    ) -> torch.Tensor:
        # x: (b, l, d_model)
        # query, key, value: (b, l, d_model)
        query, key, value = self.layernorm_qkv(x).chunk(3, dim=-1)
        query = self.q_ln(query).to(query.dtype)
        key = self.k_ln(key).to(query.dtype)

        b, l, _ = query.shape
        # (b, l, d_model) -> (b, l, h, d_head)
        query = query.view(b, l, self.n_heads, self.head_dim)
        key = key.view(b, l, self.n_heads, self.head_dim)
        value = value.view(b, l, self.n_heads, self.head_dim)
        query, key = self.rotary(query, key)
        # (b, l, h, d_head) -> (b, h, l, d_head)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        attention_mask = None
        if sequence_id is not None:
            # sequence_id: (b, l) -> attention_mask: (b, 1, l, l)
            attention_mask = (
                sequence_id.unsqueeze(-1) == sequence_id.unsqueeze(-2)
            ).unsqueeze(1)
        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
        )
        # (b, h, l, d_head) -> (b, l, d_model)
        context = context.transpose(1, 2).reshape(b, l, -1)
        return self.out_proj(context)


class UnifiedTransformerBlock(nn.Module):
    """One pre-normalized ESMC attention and SwiGLU block."""

    def __init__(self, d_model: int, n_heads: int, scaling_factor: float) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = _make_ffn(d_model)
        self.scaling_factor = scaling_factor

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None,
    ) -> torch.Tensor:
        # x: (b, l, d_model)
        x = x + self.attn(x, sequence_id) / self.scaling_factor
        return x + self.ffn(x) / self.scaling_factor


class TransformerStack(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int) -> None:
        super().__init__()
        scaling_factor = math.sqrt(n_layers / 36)
        self.blocks = nn.ModuleList(
            [
                UnifiedTransformerBlock(d_model, n_heads, scaling_factor)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None,
        output_hidden_states: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: (b, l, d_model)
        hidden_states: list[torch.Tensor] | None = (
            [] if output_hidden_states else None
        )
        for block in self.blocks:
            if hidden_states is not None:
                hidden_states.append(x)
            x = block(x, sequence_id)
        x = self.norm(x)
        if hidden_states is None:
            return x, None
        hidden_states.append(x)
        # hidden_states: (n_layers + 1, b, l, d_model)
        return x, torch.stack(hidden_states, dim=0)


class ESMCModel(PreTrainedModel):
    """Bare ESMC encoder compatible with released Hugging Face checkpoints."""

    config_class = ESMCConfig
    base_model_prefix = "esmc"
    _no_split_modules = ["UnifiedTransformerBlock"]
    _keys_to_ignore_on_load_unexpected = [r"\._extra_state$"]
    _checkpoint_conversion_mapping = {
        r"\.attn\.layernorm_qkv\.layer_norm_weight$": ".attn.layernorm_qkv.0.weight",
        r"\.attn\.layernorm_qkv\.layer_norm_bias$": ".attn.layernorm_qkv.0.bias",
        r"\.attn\.layernorm_qkv\.weight$": ".attn.layernorm_qkv.1.weight",
        r"\.ffn\.layer_norm_weight$": ".ffn.0.weight",
        r"\.ffn\.layer_norm_bias$": ".ffn.0.bias",
        r"\.ffn\.fc1_weight$": ".ffn.1.weight",
        r"\.ffn\.fc2_weight$": ".ffn.3.weight",
    }

    def __init__(self, config: ESMCConfig) -> None:
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.transformer = TransformerStack(
            config.d_model,
            config.n_heads,
            config.n_layers,
        )
        self.post_init()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str],
        *model_args: object,
        **kwargs: Any,
    ) -> ESMCModel:
        """Load either canonical fused-key or plain-PyTorch ESMC checkpoints."""
        kwargs.setdefault("key_mapping", cls._checkpoint_conversion_mapping)
        return super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            **kwargs,
        )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed = value

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sequence_id: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **_: object,
    ) -> ESMCOutput | tuple[torch.Tensor, ...]:
        # input_ids, attention_mask, sequence_id: (b, l)
        output_hidden_states = (
            self.config.output_hidden_states
            if output_hidden_states is None
            else output_hidden_states
        )
        return_dict = (
            self.config.use_return_dict if return_dict is None else return_dict
        )

        if sequence_id is None:
            if attention_mask is None:
                attention_mask = input_ids != self.config.pad_token_id
            sequence_id = attention_mask.to(torch.long) - 1

        # input_ids: (b, l) -> hidden: (b, l, d_model)
        hidden = self.embed(input_ids)
        hidden, hidden_states = self.transformer(
            hidden,
            sequence_id,
            output_hidden_states,
        )
        if not return_dict:
            return (
                (hidden, hidden_states)
                if hidden_states is not None
                else (hidden,)
            )
        return ESMCOutput(last_hidden_state=hidden, hidden_states=hidden_states)


__all__ = ["ESMCConfig", "ESMCModel", "ESMCOutput"]
