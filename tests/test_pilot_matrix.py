"""v14 latent-step damage curve: probe variants, cache slicing,
segment norms, curve interpretation, code-continuation quality, and
the packing evaluator.

v12 proved config rope_theta (10000) was 100x off the model's own
rotary buffer (theta ~1,000,000); relocating with the model inv_freq
transferred the planted fact from a prompt-only cache. v13 showed
the full 40-step latent cache still does not transfer. v14 slices
one trajectory's cache per latent step to find where recall dies.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location(
    "pilot_phase0", ROOT / "kaggle" / "pilot_phase0.py"
)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class TestProbeVariants(unittest.TestCase):
    def test_curve_steps_plus_cut_and_controls(self):
        variants = pilot.probe_variants(latent_steps=40)
        self.assertEqual(
            [v["name"] for v in variants],
            ["steps_0", "steps_1", "steps_5", "steps_10", "steps_20",
             "steps_40", "prompt_only_after_latent", "no_cache",
             "positive_plain"],
        )
        self.assertEqual([v["slice_steps"] for v in variants[:6]],
                         [0, 1, 5, 10, 20, 40])
        self.assertTrue(all(v["fact"] == pilot.SECRET
                            for v in variants[:7]))
        self.assertTrue(variants[6]["after_latent"])
        self.assertEqual(variants[6]["slice_steps"], 0)
        self.assertIsNone(variants[7]["fact"])
        self.assertTrue(variants[8]["fact_in_prompt"])
        self.assertIn(pilot.SECRET, pilot.POSITIVE_TAIL)
        self.assertEqual(pilot.ANSWER_PREFILL,
                         "The calibration constant is")

    def test_curve_caps_at_latent_steps(self):
        names = [v["name"] for v in pilot.probe_variants(12)]
        self.assertIn("steps_12", names)
        self.assertNotIn("steps_20", names)


import dataclasses


@dataclasses.dataclass
class FakeAgent:
    prompt_tokens: int = 4
    cache: list = None

    def __post_init__(self):
        import numpy as np

        if self.cache is not None:
            return
        total = self.prompt_tokens + 3
        self.cache = [
            (np.ones((1, 2, total, 8)), np.full((1, 2, total, 8), 2.0))
            for _ in range(2)
        ]


class TestSliceAndNorms(unittest.TestCase):
    def test_slice_keeps_prefix_and_original_untouched(self):
        agent = FakeAgent()
        sliced = pilot.slice_agent_cache(agent, 5)
        self.assertEqual(sliced.cache[0][0].shape[2], 5)
        self.assertEqual(agent.cache[0][0].shape[2], 7)
        self.assertEqual(sliced.prompt_tokens, 4)

    def test_segment_norms_prompt_vs_latent(self):
        norms = pilot.cache_segment_norms(FakeAgent())
        self.assertEqual(norms["prompt_tokens"], 4)
        self.assertEqual(norms["latent_tokens"], 3)
        # key vectors are ones(8): norm sqrt(8); values 2.0: 2*sqrt(8)
        self.assertAlmostEqual(norms["key_prompt_norm_mean"], 8 ** 0.5)
        self.assertAlmostEqual(norms["key_latent_norm_mean"], 8 ** 0.5)
        self.assertAlmostEqual(norms["value_latent_norm_mean"],
                               2 * 8 ** 0.5)


class TestInterpretCurve(unittest.TestCase):
    def found(self, curve, prompt_after=True, no_cache=False,
              positive=True):
        out = {f"steps_{n}": hit for n, hit in curve.items()}
        out["prompt_only_after_latent"] = prompt_after
        out["no_cache"] = no_cache
        out["positive_plain"] = positive
        return out

    def test_immediate_damage_at_step_one(self):
        result = pilot.interpret_curve(self.found(
            {0: True, 1: False, 5: False, 40: False}))
        self.assertEqual(result["first_miss_step"], 1)
        self.assertTrue(result["verdict"].startswith("immediate"))
        self.assertTrue(result["prompt_segment_intact"])

    def test_gradual_damage_names_break_point(self):
        result = pilot.interpret_curve(self.found(
            {0: True, 1: True, 5: True, 10: False, 40: False}))
        self.assertEqual(result["first_miss_step"], 10)
        self.assertTrue(result["verdict"].startswith("gradual"))
        self.assertIn("cap latent steps", result["remedy"])

    def test_no_damage_and_prompt_broken(self):
        result = pilot.interpret_curve(self.found({0: True, 40: True}))
        self.assertIsNone(result["first_miss_step"])
        result = pilot.interpret_curve(self.found(
            {0: False, 40: False}, prompt_after=False))
        self.assertTrue(result["verdict"].startswith(
            "prompt_segment_broken"))
        self.assertFalse(result["prompt_segment_intact"])

    def test_leak_and_positive_failure(self):
        self.assertTrue(pilot.interpret_curve(self.found(
            {0: True}, no_cache=True))["verdict"].startswith("probe_leaks"))
        self.assertTrue(pilot.interpret_curve(self.found(
            {0: True}, positive=False))["verdict"].startswith(
                "prefill_or_model"))


class TestCodeQualityAndEvaluator(unittest.TestCase):
    def test_quality_pass_and_fail(self):
        good = "    import math\n    return [(0.5, 0.5, 0.5)]\n```"
        self.assertTrue(pilot.code_continuation_quality(good)["pass"])
        bad = "We need to think about circles.\n" * 3
        self.assertFalse(pilot.code_continuation_quality(bad)["pass"])

    def test_extract_program_cuts_fence(self):
        program = pilot.extract_program(
            pilot.CODE_PREFILL,
            "\n    return [(0.5, 0.5, 0.5)] * n\n```\nDone.")
        self.assertTrue(program.startswith("def solve(n):"))
        self.assertNotIn("Done", program)

    def test_evaluator_valid_grid(self):
        source = (
            "import math\n"
            "def solve(n):\n"
            "    k = math.ceil(math.sqrt(n))\n"
            "    r = 0.5 / k\n"
            "    return [((i % k) * 2 * r + r, (i // k) * 2 * r + r, r)"
            " for i in range(n)]\n"
        )
        result = pilot.evaluate_packing(source)
        self.assertTrue(result["valid"], result)
        self.assertAlmostEqual(result["score_n10"], 10 * 0.5 / 4)

    def test_evaluator_rejects_overlap_and_garbage(self):
        overlap = "def solve(n):\n    return [(0.5, 0.5, 0.5)] * n\n"
        result = pilot.evaluate_packing(overlap)
        self.assertFalse(result["valid"])
        self.assertEqual(result["stage"], "solve(5)")
        garbage = pilot.evaluate_packing("this is not python (")
        self.assertFalse(garbage["valid"])
        self.assertEqual(garbage["stage"], "load")


if __name__ == "__main__":
    unittest.main()
