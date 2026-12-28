"""v12 insertion dissection: variant separation and interpretation.

v11 locked insertion_breaks_it. v12 varies only insertion mechanics
on a prompt-only agent cache: baseline mid-turn splice, no
relocation, cache as prefix, relocation with the model's own
inv_freq (v11 read rope_theta from config with a silent default).
Tail position_ids already continued after head + cache in v11, so
that suspect is audited in code, not re-run as a condition.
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
    def test_six_conditions_prompt_only_cache(self):
        variants = pilot.probe_variants(latent_steps=40)
        self.assertEqual(
            [v["name"] for v in variants],
            ["baseline_mid", "mid_no_relocate", "prefix",
             "mid_model_inv_freq", "no_cache", "positive_plain"],
        )
        for v in variants[:4]:
            self.assertEqual(v["fact"], pilot.SECRET)
            self.assertEqual(v["latent_steps"], 0)
        self.assertEqual(
            [v["insertion"] for v in variants[:4]],
            ["mid", "mid_no_relocate", "prefix", "mid_model_inv_freq"],
        )
        self.assertIsNone(variants[4]["fact"])
        self.assertTrue(variants[5]["fact_in_prompt"])
        self.assertIn(pilot.SECRET, pilot.POSITIVE_TAIL)
        self.assertEqual(pilot.ANSWER_PREFILL,
                         "The calibration constant is")


class TestInterpretMatrix(unittest.TestCase):
    def found(self, hits=(), no_cache=False, positive=True):
        out = {n: n in hits for n in pilot.CACHE_CONDITIONS}
        out["no_cache"] = no_cache
        out["positive_plain"] = positive
        return out

    def test_no_hit_means_dissect_formula(self):
        self.assertTrue(pilot.interpret_matrix(self.found())
                        .startswith("insertion_still_breaks_it"))

    def test_first_hit_names_component(self):
        for name in pilot.CACHE_CONDITIONS:
            text = pilot.interpret_matrix(self.found(hits=(name,)))
            self.assertTrue(text.startswith(f"first_hit={name}"), text)

    def test_leak_and_positive_failure(self):
        self.assertTrue(pilot.interpret_matrix(
            self.found(hits=("prefix",), no_cache=True))
            .startswith("probe_leaks"))
        self.assertTrue(pilot.interpret_matrix(
            self.found(positive=False)).startswith("prefill_or_model"))


if __name__ == "__main__":
    unittest.main()
