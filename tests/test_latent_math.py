import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avenia_swarm.latent_math import (  # noqa: E402
    alignment_matrix,
    apply_rope,
    latent_embedding,
    relocate_keys,
)

THETA = 1_000_000.0  # Qwen2.5 rope_theta


class TestAlignment(unittest.TestCase):
    def test_tied_embeddings_recover_shrunk_identity(self):
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(500, 64)).astype(np.float32)
        wa, gamma = alignment_matrix(emb, emb)
        self.assertAlmostEqual(gamma, float(np.mean(np.linalg.norm(emb, axis=1))), places=4)
        mapped = emb @ wa.T
        # Wa maps output embeddings back onto input embeddings closely.
        rel_err = np.linalg.norm(mapped - emb) / np.linalg.norm(emb)
        self.assertLess(rel_err, 0.05)

    def test_latent_embedding_has_gamma_norm(self):
        rng = np.random.default_rng(1)
        emb = rng.normal(size=(200, 32)).astype(np.float32)
        wa, gamma = alignment_matrix(emb, emb)
        e = latent_embedding(rng.normal(size=32).astype(np.float32), wa, gamma)
        self.assertAlmostEqual(float(np.linalg.norm(e)), gamma, places=4)

    def test_collapsed_hidden_state_rejected(self):
        wa = np.eye(8, dtype=np.float32)
        with self.assertRaises(ValueError):
            latent_embedding(np.zeros(8, dtype=np.float32), wa, gamma=1.0)


class TestRopeRelocation(unittest.TestCase):
    def test_relocation_equals_absolute_rope(self):
        rng = np.random.default_rng(2)
        raw = rng.normal(size=(2, 17, 128)).astype(np.float32)  # heads, seq, head_dim
        start, delta = 130, 4096
        cached = apply_rope(raw, np.arange(start, start + 17), THETA)
        relocated = relocate_keys(cached, delta, THETA)
        direct = apply_rope(raw, np.arange(start + delta, start + delta + 17), THETA)
        np.testing.assert_allclose(relocated, direct, rtol=1e-4, atol=1e-5)

    def test_zero_delta_is_identity(self):
        keys = np.random.default_rng(3).normal(size=(1, 5, 64)).astype(np.float32)
        np.testing.assert_array_equal(relocate_keys(keys, 0, THETA), keys)

    def test_relocation_preserves_norms(self):
        rng = np.random.default_rng(4)
        keys = rng.normal(size=(2, 9, 128)).astype(np.float32)
        moved = relocate_keys(keys, 777, THETA)
        np.testing.assert_allclose(
            np.linalg.norm(moved, axis=-1), np.linalg.norm(keys, axis=-1), rtol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
