"""v11 KV diagnostic matrix: variant separation and interpretation.

The matrix only isolates the breakage if the five conditions differ
solely in where the fact lives and each outcome pattern maps to one
named cause. v11 adds the plain positive control: if the fact in the
summarizer's own prompt does not surface under the forced answer
prefill, cache variants prove nothing.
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
    def test_five_variants_differ_only_in_fact_location(self):
        variants = pilot.probe_variants(latent_steps=40)
        self.assertEqual(
            [v["name"] for v in variants],
            ["prompt_only_cache", "latent_full_cache",
             "wrong_secret_cache", "no_cache", "positive_plain"],
        )
        by_name = {v["name"]: v for v in variants}
        self.assertEqual(by_name["prompt_only_cache"]["latent_steps"], 0)
        self.assertEqual(by_name["latent_full_cache"]["latent_steps"], 40)
        self.assertEqual(
            by_name["prompt_only_cache"]["fact"],
            by_name["latent_full_cache"]["fact"],
        )
        self.assertNotEqual(
            by_name["wrong_secret_cache"]["fact"],
            by_name["latent_full_cache"]["fact"],
        )
        self.assertIsNone(by_name["no_cache"]["fact"])
        self.assertIsNone(by_name["positive_plain"]["fact"])
        self.assertTrue(by_name["positive_plain"]["fact_in_prompt"])
        self.assertIn(pilot.SECRET, pilot.POSITIVE_TAIL)
        self.assertEqual(
            pilot.ANSWER_PREFILL, "The calibration constant is"
        )
        self.assertEqual(pilot.CODE_PREFILL, "```python\ndef solve(n):")

    def test_wrong_secret_prompt_never_contains_true_secret(self):
        prompt = pilot.secret_prompt(pilot.WRONG_SECRET)
        self.assertIn(pilot.WRONG_SECRET, prompt)
        self.assertNotIn(pilot.SECRET, prompt)
        self.assertNotIn(pilot.SECRET, pilot.PROBLEM)
        self.assertNotIn(pilot.SECRET, pilot.PROBE_TAIL)


class TestInterpretMatrix(unittest.TestCase):
    def found(self, prompt_only, latent_full, wrong=False, none=False,
              positive=True):
        return {
            "prompt_only_cache": prompt_only,
            "latent_full_cache": latent_full,
            "wrong_secret_cache": wrong,
            "no_cache": none,
            "positive_plain": positive,
        }

    def test_positive_plain_failure_blames_prefill_or_model(self):
        self.assertTrue(
            pilot.interpret_matrix(
                self.found(False, False, positive=False)
            ).startswith("prefill_or_model")
        )

    def test_both_transfer(self):
        self.assertTrue(
            pilot.interpret_matrix(self.found(True, True))
            .startswith("transfer_works")
        )

    def test_prompt_only_transfer_blames_latent_positions(self):
        self.assertTrue(
            pilot.interpret_matrix(self.found(True, False))
            .startswith("latent_positions_break_it")
        )

    def test_neither_transfer_blames_insertion(self):
        self.assertTrue(
            pilot.interpret_matrix(self.found(False, False))
            .startswith("insertion_breaks_it")
        )

    def test_fact_in_control_means_probe_leaks(self):
        for kwargs in ({"wrong": True}, {"none": True}):
            self.assertTrue(
                pilot.interpret_matrix(self.found(True, True, **kwargs))
                .startswith("probe_leaks")
            )


if __name__ == "__main__":
    unittest.main()
