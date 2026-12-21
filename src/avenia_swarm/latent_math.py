"""Pure-math core of latent reasoning and KV-cache relocation.

NumPy only, no torch: every identity the GPU engine relies on is proven
here in unit tests before a Kaggle minute is spent on it.

Two mechanisms from SwarmEvolve (arXiv:2611.08483):

1. Latent step: ``e_{t+1} = gamma * Wa h_t / ||Wa h_t||`` where ``Wa`` is
   the ridge-regression alignment from output-embedding space to
   input-embedding space and ``gamma`` the mean input-embedding norm.
2. KV relocation: cached keys carry RoPE rotation for their original
   positions. Moving a block by offset ``delta`` requires rotating each
   key by ``delta`` more positions; values carry no position.
"""

from __future__ import annotations

import numpy as np


def alignment_matrix(
    input_embeddings: np.ndarray,
    output_embeddings: np.ndarray,
    ridge: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Solve for Wa and gamma from the model's embedding tables.

    ``input_embeddings`` and ``output_embeddings`` are (vocab, hidden).
    Wa minimizes ``||Wa @ output.T - input.T||^2 + ridge * ||Wa||^2``.
    For tied embeddings Wa is a shrunk identity, which the solver
    recovers on its own; nothing is special-cased.

    Returns ``(Wa, gamma)`` with Wa of shape (hidden, hidden) float32.
    """
    if input_embeddings.shape != output_embeddings.shape:
        raise ValueError("embedding tables must share shape")
    e_in = input_embeddings.astype(np.float64)
    e_out = output_embeddings.astype(np.float64)
    hidden = e_in.shape[1]
    gram = e_out.T @ e_out + ridge * np.eye(hidden)
    cross = e_in.T @ e_out
    wa = np.linalg.solve(gram.T, cross.T).T
    gamma = float(np.mean(np.linalg.norm(e_in, axis=1)))
    return wa.astype(np.float32), gamma


def latent_embedding(hidden_state: np.ndarray, wa: np.ndarray, gamma: float) -> np.ndarray:
    """One latent step's input embedding from the last hidden state."""
    mapped = wa @ hidden_state.astype(np.float32)
    norm = float(np.linalg.norm(mapped))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("latent hidden state collapsed or diverged")
    return (gamma * mapped / norm).astype(np.float32)


def rope_inv_freq(head_dim: int, theta: float) -> np.ndarray:
    """RoPE inverse frequencies, HuggingFace convention."""
    if head_dim % 2:
        raise ValueError("head_dim must be even")
    exponents = np.arange(0, head_dim, 2, dtype=np.float64) / head_dim
    return 1.0 / (theta**exponents)


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope(keys: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Apply RoPE to raw keys at absolute positions.

    ``keys`` shape (..., seq, head_dim); ``positions`` shape (seq,).
    Mirrors HuggingFace Qwen2: freqs duplicated across halves,
    ``k * cos + rotate_half(k) * sin``.
    """
    head_dim = keys.shape[-1]
    inv_freq = rope_inv_freq(head_dim, theta)
    angles = np.outer(positions.astype(np.float64), inv_freq)  # (seq, head_dim/2)
    emb = np.concatenate([angles, angles], axis=-1)
    cos = np.cos(emb).astype(keys.dtype)
    sin = np.sin(emb).astype(keys.dtype)
    return keys * cos + _rotate_half(keys) * sin


def relocate_keys(keys: np.ndarray, delta: int, theta: float) -> np.ndarray:
    """Rotate already-RoPE'd keys by ``delta`` additional positions.

    Identity proven in tests: relocating a key cached at position p by
    delta equals applying RoPE at position p + delta to the raw key.
    This is what makes concatenating another agent's KV cache sound.
    """
    if delta == 0:
        return keys
    seq = keys.shape[-2]
    return apply_rope(keys, np.full(seq, delta, dtype=np.int64), theta)
