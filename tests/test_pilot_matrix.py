"""v13 production latent path: probe variants, interpretation,
code-continuation quality, and the packing evaluator.

v12 proved config rope_theta (10000) was 100x off the model's own
rotary buffer (theta ~1,000,000); relocating with the model inv_freq
transferred the planted fact. v13 makes that the engine default and
tests the production path: one full latent agent probe plus all
focus agents' caches concatenated into one summarizer.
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
    def test_latent_full_plus_controls(self):
        variants = pilot.probe_variants(latent_steps=40)
        self.assertEqual(
            [v["name"] for v in variants],
            ["latent_full", "no_cache", "positive_plain"],
        )
        latent = variants[0]
        self.assertEqual(latent["fact"], pilot.SECRET)
        self.assertEqual(latent["latent_steps"], 40)
        self.assertEqual(latent["insertion"], "mid")
        self.assertIsNone(variants[1]["fact"])
        self.assertTrue(variants[2]["fact_in_prompt"])
        self.assertIn(pilot.SECRET, pilot.POSITIVE_TAIL)
        self.assertEqual(pilot.ANSWER_PREFILL,
                         "The calibration constant is")


class TestInterpretProbe(unittest.TestCase):
    def found(self, latent=False, no_cache=False, positive=True):
        return {"latent_full": latent, "no_cache": no_cache,
                "positive_plain": positive}

    def test_latent_hit_is_production_transfer(self):
        self.assertTrue(pilot.interpret_probe(self.found(latent=True))
                        .startswith("production_path_transfers"))

    def test_latent_miss_names_latent_positions(self):
        self.assertTrue(pilot.interpret_probe(self.found())
                        .startswith("latent_cache_still_unreadable"))

    def test_leak_and_positive_failure(self):
        self.assertTrue(pilot.interpret_probe(
            self.found(latent=True, no_cache=True))
            .startswith("probe_leaks"))
        self.assertTrue(pilot.interpret_probe(
            self.found(positive=False)).startswith("prefill_or_model"))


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
