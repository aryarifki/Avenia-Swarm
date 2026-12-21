import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avenia_swarm import (  # noqa: E402
    Archive,
    Candidate,
    SwarmConfig,
    SwarmType,
    VIBETHINKER_3B,
    QWEN3_4B,
    agent_prompts,
    focuses_for,
    select_novel,
)


class TestConfig(unittest.TestCase):
    def test_paper_scale_defaults(self):
        cfg = SwarmConfig()
        self.assertEqual(cfg.total_swarms, 10)
        self.assertEqual(cfg.total_agents, 450)
        self.assertEqual(cfg.latent_steps, 40)
        self.assertEqual(cfg.keep_per_swarm, 30)

    def test_kv_arithmetic(self):
        # 2 (K+V) * 36 layers * 2 KV heads * 128 dim * 2 bytes
        self.assertEqual(VIBETHINKER_3B.kv_bytes_per_token, 36_864)
        self.assertEqual(QWEN3_4B.kv_bytes_per_token, 147_456)
        self.assertEqual(QWEN3_4B.kv_bytes_per_token, 4 * VIBETHINKER_3B.kv_bytes_per_token)

    def test_invalid_keep_rejected(self):
        with self.assertRaises(ValueError):
            SwarmConfig(agents_per_swarm=10, keep_per_swarm=11)

    def test_summarizer_temperatures(self):
        cfg = SwarmConfig()
        self.assertEqual(cfg.summarizer_temperature(SwarmType.REFINEMENT), 0.3)
        self.assertEqual(cfg.summarizer_temperature(SwarmType.EXPLORATION), 0.8)


class TestFocuses(unittest.TestCase):
    def test_matrix_is_45_unique(self):
        focus = focuses_for(SwarmType.REFINEMENT)[0]
        prompts = agent_prompts(SwarmType.REFINEMENT, focus, 45)
        rendered = [p.render() for p in prompts]
        self.assertEqual(len(set(rendered)), 45)

    def test_wrong_focus_family_rejected(self):
        perspective = focuses_for(SwarmType.EXPLORATION)[0]
        with self.assertRaises(ValueError):
            agent_prompts(SwarmType.REFINEMENT, perspective, 5)


class TestNovelty(unittest.TestCase):
    def test_keeps_distinct_and_seeds_at_mean(self):
        # Two tight clusters plus one agent exactly at the mean.
        states = [
            [0.0, 0.0],
            [1.0, 0.01],
            [1.0, -0.01],
            [-1.0, 0.01],
            [-1.0, -0.01],
            [0.01, 1.0],
            [-0.01, -1.0],
        ]
        selected = select_novel(states, keep=4)
        self.assertEqual(selected[0], 0)  # seed: closest to the mean
        self.assertEqual(len(selected), 4)
        self.assertEqual(len(set(selected)), 4)
        # Both x-clusters and at least one y extreme must be represented.
        self.assertTrue(any(i in (1, 2) for i in selected))
        self.assertTrue(any(i in (3, 4) for i in selected))

    def test_keep_all_and_keep_none(self):
        states = [[1.0, 0.0], [0.0, 1.0]]
        self.assertEqual(select_novel(states, keep=2), [0, 1])
        self.assertEqual(select_novel(states, keep=0), [])

    def test_deterministic(self):
        rng = random.Random(7)
        states = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(45)]
        self.assertEqual(select_novel(states, 30), select_novel(states, 30))


class TestArchive(unittest.TestCase):
    def make(self, program: str, score: float) -> Candidate:
        return Candidate(program=program, score=score, round_index=0, swarm_type="refinement")

    def test_duplicate_rejected_and_best_order(self):
        archive = Archive()
        self.assertTrue(archive.add(self.make("print(1)", 0.5)))
        self.assertFalse(archive.add(self.make("print(1)", 0.9)))
        archive.add(self.make("print(2)", 0.7))
        self.assertEqual([c.score for c in archive.best(2)], [0.7, 0.5])

    def test_roundtrip_persistence(self):
        archive = Archive()
        archive.add(self.make("x = 1", 0.25))
        archive.add(self.make("x = 2", 0.75))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.jsonl"
            archive.save(path)
            loaded = Archive.load(path)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded.best(1)[0].program, "x = 2")


if __name__ == "__main__":
    unittest.main()
