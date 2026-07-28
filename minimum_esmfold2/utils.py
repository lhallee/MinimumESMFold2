"""Small shared helpers that are not tied to a model class."""

from __future__ import annotations

import random
import numpy as np
import torch
import torch.nn.functional as F
from collections.abc import Iterator
from contextlib import contextmanager
from torch import Tensor


def _compute_swiglu_hidden_size(d_model: int, expansion_ratio: int) -> int:
    return expansion_ratio * d_model


def gather_token_to_atom(token_features: Tensor, atom_to_token_idx: Tensor) -> Tensor:
    """Broadcast amino-acid token features to atom features."""
    # token_features: (b, l, d); atom_to_token_idx: (b, a)
    expanded_idx = atom_to_token_idx.unsqueeze(-1).expand(
        -1, -1, token_features.size(-1)
    )  # (b, a, d)
    return torch.gather(token_features, 1, expanded_idx)  # (b, a, d)


def scatter_atom_to_token(
    atom_features: Tensor,
    atom_to_token_idx: Tensor,
    n_tokens: int,
    atom_mask: Tensor | None = None,
) -> Tensor:
    """Mean-pool atom features back to amino-acid token features."""
    # atom_features: (b, a, d); atom_to_token_idx: (b, a); atom_mask: (b, a)
    batch_size, n_atoms, feature_dim = atom_features.shape  # b, a, d
    n_out = n_tokens
    output_token_idx = atom_to_token_idx  # (b, a)
    if atom_mask is not None:
        output_token_idx = torch.where(
            atom_mask, atom_to_token_idx, n_tokens
        )  # (b, a)
        n_out = n_tokens + 1

    expanded_idx = output_token_idx.unsqueeze(-1).expand(
        batch_size, n_atoms, feature_dim
    )  # (b, a, d)
    out = torch.zeros(
        batch_size,
        n_out,
        feature_dim,
        device=atom_features.device,
        dtype=atom_features.dtype,
    )  # (b, l_out, d)
    out.scatter_reduce_(
        1, expanded_idx, atom_features, reduce="mean", include_self=False
    )  # (b, l_out, d)
    return out[:, :n_tokens, :]  # (b, l, d)


def gather_rep_atom_coords(coords: Tensor, rep_atom_idx: Tensor) -> Tensor:
    """Gather representative atom coordinates for each amino-acid token."""
    # coords: (b, a, 3); rep_atom_idx: (b, l)
    expanded_idx = rep_atom_idx.unsqueeze(-1).expand(
        -1, -1, coords.size(-1)
    )  # (b, l, 3)
    return torch.gather(coords, 1, expanded_idx)  # (b, l, 3)


def _compute_intra_token_idx(atom_to_token: Tensor) -> Tensor:
    """Compute local atom index within each token."""
    # atom_to_token: (b, a)
    same_as_prev = F.pad(
        atom_to_token[:, 1:] == atom_to_token[:, :-1], (1, 0), value=False
    )  # (b, a)
    ones = torch.ones_like(atom_to_token)  # (b, a)
    cumsum = torch.cumsum(ones, dim=-1)  # (b, a)
    group_start = cumsum.masked_fill(same_as_prev, 0)  # (b, a)
    group_start = torch.cummax(group_start, dim=-1).values  # (b, a)
    return cumsum - group_start  # (b, a)


def _categorical_mean(logits: Tensor, start: float, end: float) -> Tensor:
    """Expected value over evenly spaced bins with open interval centers."""
    # logits: (..., c)
    n_bins = logits.shape[-1]
    edges = torch.linspace(
        start, end, n_bins + 1, device=logits.device, dtype=torch.float32
    )  # (c + 1,)
    bin_centers = (edges[:-1] + edges[1:]) / 2  # (c,)
    return (
        logits.float().softmax(-1) @ bin_centers.unsqueeze(1)
    ).squeeze(-1)  # (...)


@contextmanager
def _seed_context(seed: int | None, *, cuda: bool = True) -> Iterator[None]:
    """Temporarily set RNG seeds around diffusion sampling."""
    if seed is None:
        yield
        return

    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()  # (n_cpu_rng_state_bytes,)
    cuda_states = (
        torch.cuda.get_rng_state_all() if cuda and torch.cuda.is_available() else None
    )  # one (n_cuda_rng_state_bytes,) tensor per CUDA device, or None

    seed = int(seed) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
