"""v15 production cap: probe variants, cache slicing, segment
norms, curve and production interpretation, code-continuation
quality, and the packing evaluator.

v12 proved config rope_theta (10000) was 100x off the model's own
rotary buffer (theta ~1,000,000); relocating with the model inv_freq
transferred the planted fact from a prompt-only cache. v13 showed
the full 40-step latent cache still does not transfer and the
12-agent concatenation degenerated. v14's curve: fact survives
20 latent steps, gone at 40. v15 caps production at 20 and narrows
the break point with 25/30/35 slices.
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
            ["steps_20", "steps_25", "steps_30", "steps_35",
             "steps_40", "prompt_only_after_latent", "no_cache",
             "positive_plain"],
        )
        self.assertEqual([v["slice_steps"] for v in variants[:5]],
                         [20, 25, 30, 35, 40])
        self.assertTrue(all(v["fact"] == pilot.SECRET
                            for v in variants[:6]))
        self.assertTrue(variants[5]["after_latent"])
        self.assertEqual(variants[5]["slice_steps"], 0)
        self.assertIsNone(variants[6]["fact"])
        self.assertTrue(variants[7]["fact_in_prompt"])
        self.assertEqual(pilot.CAP_STEPS, 20)
        self.assertIn(pilot.SECRET, pilot.POSITIVE_TAIL)
        self.assertEqual(pilot.ANSWER_PREFILL,
                         "The calibration constant is")

    def test_curve_caps_at_latent_steps(self):
        names = [v["name"] for v in pilot.probe_variants(32)]
        self.assertIn("steps_30", names)
        self.assertIn("steps_32", names)
        self.assertNotIn("steps_35", names)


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


class TestInterpretProduction(unittest.TestCase):
    def test_cap20_sane_narrows_break_point(self):
        curve = {"curve": {"20": True, "25": True, "30": False,
                           "35": False, "40": False}}
        result = pilot.interpret_production(
            True, {"valid": True, "score_n10": 1.25}, curve)
        self.assertTrue(result["verdict"].startswith(
            "cap20_production_sane"))
        self.assertEqual(result["break_point_interval"], [25, 30])
        self.assertTrue(result["cap20_provisional_default"])
        self.assertEqual(result["evaluator_score_n10"], 1.25)

    def test_cap20_degenerate_not_default(self):
        curve = {"curve": {"20": True, "40": False}}
        result = pilot.interpret_production(
            False, {"valid": False, "stage": "load"}, curve)
        self.assertTrue(result["verdict"].startswith(
            "cap20_production_degenerate"))
        self.assertFalse(result["cap20_provisional_default"])
        self.assertFalse(result["evaluator_valid"])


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


class TestAgentCountCurve(unittest.TestCase):
    def test_nested_round_robin_subsets(self):
        focus = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
        order = pilot.nested_subset_order(focus)
        self.assertEqual(order, [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11])
        for n in pilot.AGENT_CURVE_COUNTS:
            subset = order[:n]
            self.assertEqual(len(set(subset)), n)
        # Nested: each smaller subset is a prefix of the larger.
        self.assertEqual(order[:1], order[:3][:1])
        self.assertEqual(order[:3], order[:6][:3])
        self.assertEqual(order[:6], order[:12][:6])
        # Focus-balanced at 3 and 6.
        self.assertEqual({focus[i] for i in order[:3]}, {"a", "b", "c"})
        self.assertEqual(
            [focus[i] for i in order[:6]].count("a"), 2)

    def _points(self, valid):
        return {n: {"valid": v, "total_latent_positions": 20 * n}
                for n, v in valid.items()}

    def test_valid_up_to_six_implicates_latent_load(self):
        out = pilot.interpret_agent_curve(
            self._points({1: True, 3: True, 6: True, 12: False}),
            prompt_only_valid=True, sanity_pass=True)
        self.assertEqual(out["last_valid_agents"], 6)
        self.assertEqual(out["first_invalid_agents"], 12)
        self.assertTrue(out["validity_monotonic"])
        self.assertTrue(out["latent_load_implicated"])
        self.assertIn("valid_up_to_6_agents", out["verdict"])
        self.assertEqual(
            out["total_latent_positions_by_count"]["12"], 240)

    def test_all_valid_and_none_valid(self):
        out = pilot.interpret_agent_curve(
            self._points({1: True, 3: True, 6: True, 12: True}),
            prompt_only_valid=True, sanity_pass=True)
        self.assertEqual(out["last_valid_agents"], 12)
        self.assertIsNone(out["first_invalid_agents"])
        self.assertFalse(out["latent_load_implicated"])
        out = pilot.interpret_agent_curve(
            self._points({1: False, 3: False, 6: False, 12: False}),
            prompt_only_valid=False, sanity_pass=True)
        self.assertIsNone(out["last_valid_agents"])
        self.assertIn("no_valid_point", out["verdict"])

    def test_sanity_failure_voids_curve(self):
        out = pilot.interpret_agent_curve(
            self._points({1: True, 12: False}),
            prompt_only_valid=True, sanity_pass=False)
        self.assertIn("summarizer_broken", out["verdict"])


class TestGenerationFormatV17(unittest.TestCase):
    def test_extract_first_block_stops_at_fence(self):
        block = pilot.extract_code_block(
            pilot.CODE_PREFILL,
            "\n    return [(0.5, 0.5, 0.5)] * n\n```\n"
            "Explanation that must not reach the evaluator.\n"
            "```python\ndef solve(n):\n    return []\n```",
            new_tokens=200)
        self.assertEqual(block["stopped_by"], "fence")
        self.assertTrue(block["fence_emitted"])
        self.assertNotIn("Explanation", block["program"])
        self.assertEqual(block["program"].count("def solve"), 1)

    def test_extract_no_fence_token_limit(self):
        block = pilot.extract_code_block(
            pilot.CODE_PREFILL,
            "\n    return [(0.5, 0.5, 0.5)] * n",
            new_tokens=pilot.SOLVE_MAX_NEW_TOKENS)
        self.assertEqual(block["stopped_by"], "token_limit")
        self.assertFalse(block["fence_emitted"])
        self.assertEqual(block["token_budget"], 256)

    def test_extract_no_fence_ended_early(self):
        block = pilot.extract_code_block(
            pilot.CODE_PREFILL, "\n    return []", new_tokens=12)
        self.assertEqual(block["stopped_by"], "ended_without_fence")

    def test_sanity_floor_invalid_voids_curve(self):
        points = {n: {"valid": True,
                      "total_latent_positions": 20 * n}
                  for n in (1, 3, 6, 12)}
        out = pilot.interpret_agent_curve_v17(
            points, prompt_only_valid=True, sanity_valid=False)
        self.assertIn("format_or_model_floor_invalid",
                      out["verdict"])
        self.assertFalse(out["sanity_floor_valid"])
        self.assertFalse(out["latent_load_implicated"])

    def test_sanity_floor_valid_curve_readable(self):
        points = {n: {"valid": n <= 6,
                      "total_latent_positions": 20 * n}
                  for n in (1, 3, 6, 12)}
        out = pilot.interpret_agent_curve_v17(
            points, prompt_only_valid=True, sanity_valid=True)
        self.assertTrue(out["sanity_floor_valid"])
        self.assertEqual(out["last_valid_agents"], 6)
        self.assertTrue(out["latent_load_implicated"])


class TestIndentedPrefillV18(unittest.TestCase):
    def test_prefill_ends_newline_indent(self):
        self.assertEqual(
            pilot.CODE_PREFILL, "```python\ndef solve(n):\n    ")

    def test_body_continuation_extracts_valid_program(self):
        # Model starts inside the body: no leading newline/indent
        # of its own, exactly the v17 failure shape inverted.
        block = pilot.extract_code_block(
            pilot.CODE_PREFILL,
            "return [(0.5, 0.5, 0.5)] * n\n```\nprose after",
            new_tokens=20)
        self.assertEqual(block["stopped_by"], "fence")
        self.assertTrue(
            block["program"].startswith("def solve(n):\n    return"))
        self.assertTrue(
            pilot.evaluate_packing(block["program"], ns=(1,))["valid"])
        self.assertTrue(
            pilot.code_continuation_quality(block["program"])["pass"])

    def test_floor_invalid_curve_not_readable(self):
        points = {n: {"valid": True,
                      "total_latent_positions": 20 * n}
                  for n in (1, 3, 6, 12)}
        out = pilot.interpret_agent_curve_v18(
            points, prompt_only_valid=True, sanity_valid=False)
        self.assertIn("format_or_model_floor_invalid", out["verdict"])
        self.assertFalse(out["curve_readable_as_latent_accumulation"])
        self.assertIn("not_readable", out["curve_reading"])
        self.assertFalse(out["latent_load_implicated"])

    def test_floor_valid_curve_readable(self):
        points = {n: {"valid": n <= 3,
                      "total_latent_positions": 20 * n}
                  for n in (1, 3, 6, 12)}
        out = pilot.interpret_agent_curve_v18(
            points, prompt_only_valid=True, sanity_valid=True)
        self.assertTrue(out["curve_readable_as_latent_accumulation"])
        self.assertIn("readable", out["curve_reading"])
        self.assertEqual(out["last_valid_agents"], 3)


class TestSamplingV19(unittest.TestCase):
    def _cand(self, seed, valid, scores=None, stage=None):
        ev = {"valid": valid}
        if scores is not None:
            ev["scores"] = scores
        if stage:
            ev["stage"] = stage
        return {"seed": seed, "evaluator": ev,
                "program_head": f"prog{seed}",
                "stopped_by": "fence", "new_tokens": 100}

    def test_best_valid_highest_score(self):
        cands = [self._cand(0, False, stage="load"),
                 self._cand(1, True, {"1": 0.5, "5": 1.0}),
                 self._cand(2, True, {"1": 0.5, "5": 1.2})]
        best = pilot.select_best_candidate(cands)
        self.assertEqual(best["seed"], 2)
        summary = pilot.summarize_candidates(cands)
        self.assertEqual(summary["candidates_valid"], 2)
        self.assertEqual(summary["candidates_total"], 3)
        self.assertEqual(summary["best_seed"], 2)

    def test_best_invalid_deepest_stage(self):
        cands = [self._cand(0, False, stage="load"),
                 self._cand(1, False, {"1": 0.5}, stage="solve(5)")]
        self.assertEqual(pilot.select_best_candidate(cands)["seed"], 1)

    def test_floor_invalid_even_sampled(self):
        floor = {"candidates_valid": 0, "candidates_total": 8}
        points = {n: {"candidates_valid": 0, "candidates_total": 8,
                      "valid_rate": 0.0,
                      "total_latent_positions": 20 * n,
                      "best_evaluator": {"valid": False}}
                  for n in (1, 3, 6, 12)}
        out = pilot.interpret_sampling_curve(
            floor, points, {"candidates_valid": 0,
                            "candidates_total": 8})
        self.assertIn("floor_invalid_even_sampled", out["verdict"])
        self.assertFalse(out["curve_readable_as_latent_accumulation"])

    def test_valid_up_to_count_sampled(self):
        floor = {"candidates_valid": 5, "candidates_total": 8}
        points = {}
        for n, valid in ((1, 6), (3, 3), (6, 0), (12, 0)):
            points[n] = {"candidates_valid": valid,
                         "candidates_total": 8,
                         "valid_rate": valid / 8,
                         "total_latent_positions": 20 * n,
                         "best_evaluator": {"valid": valid > 0,
                                            "scores": {"10": 2.0}}}
        out = pilot.interpret_sampling_curve(
            floor, points, {"candidates_valid": 4,
                            "candidates_total": 8})
        self.assertEqual(out["last_count_with_valid_candidate"], 3)
        self.assertTrue(out["valid_rate_falls_with_latent_load"])
        self.assertTrue(out["latent_load_implicated"])
        self.assertTrue(out["curve_readable_as_latent_accumulation"])


class TestThinkingV20(unittest.TestCase):
    def test_extract_code_after_think(self):
        text = ("<think>grid works</think>\n```python\n"
                "def solve(n):\n    return [(0.5, 0.5, 0.5)]\n```\n")
        out = pilot.extract_think_code(text, 120)
        self.assertTrue(out["think_closed"])
        self.assertEqual(out["stopped_by"], "fence")
        self.assertIn("def solve(n):", out["program"])
        self.assertNotIn("grid works", out["program"])

    def test_think_unclosed_token_limit(self):
        out = pilot.extract_think_code("<think>still going", 1024)
        self.assertFalse(out["think_closed"])
        self.assertEqual(out["stopped_by"], "think_unclosed_token_limit")
        self.assertEqual(out["program"], "")

    def test_code_without_fence_after_think(self):
        text = "</think>\ndef solve(n):\n    return []\n"
        out = pilot.extract_think_code(text, 50)
        self.assertIn("def solve(n):", out["program"])
        self.assertEqual(out["stopped_by"], "ended_without_fence")

    def test_floor_invalid_even_with_think(self):
        floor = {"candidates_valid": 0, "candidates_total": 8}
        points = {n: {"candidates_valid": 0, "candidates_total": 8,
                      "valid_rate": 0.0,
                      "total_latent_positions": 20 * n,
                      "best_evaluator": {"valid": False}}
                  for n in (1, 3, 6, 12)}
        out = pilot.interpret_thinking_curve(
            floor, points, {"candidates_valid": 0,
                            "candidates_total": 8})
        self.assertIn("floor_invalid_even_with_think", out["verdict"])
        self.assertFalse(out["floor_valid_with_think"])
        self.assertFalse(out["curve_readable_as_latent_accumulation"])

    def test_floor_valid_with_think_curve_readable(self):
        floor = {"candidates_valid": 4, "candidates_total": 8}
        points = {}
        for n, valid in ((1, 5), (3, 2), (6, 0), (12, 0)):
            points[n] = {"candidates_valid": valid,
                         "candidates_total": 8,
                         "valid_rate": valid / 8,
                         "total_latent_positions": 20 * n,
                         "best_evaluator": {"valid": valid > 0,
                                            "scores": {"10": 2.0}}}
        out = pilot.interpret_thinking_curve(
            floor, points, {"candidates_valid": 3,
                            "candidates_total": 8})
        self.assertTrue(out["floor_valid_with_think"])
        self.assertEqual(out["last_count_with_valid_candidate"], 3)
        self.assertTrue(out["latent_load_implicated"])


class TestRepairV21(unittest.TestCase):
    def test_feedback_carries_exact_error(self):
        program = "def solve(n):\n    return [(0.5, 0.5, 0.5)] * n\n"
        evaluator = {"valid": False, "stage": "solve(5)",
                     "error": "circles overlap",
                     "scores": {"1": 0.5}}
        text = pilot.repair_feedback(program, evaluator)
        self.assertIn("solve(5)", text)
        self.assertIn("circles overlap", text)
        self.assertIn("n=1: 0.5000", text)
        self.assertIn("return [(0.5, 0.5, 0.5)] * n", text)
        self.assertIn("exactly n", text)

    def test_feedback_no_partial_scores(self):
        text = pilot.repair_feedback(
            "def solve(n):\n    return []\n",
            {"valid": False, "stage": "load",
             "error": "SyntaxError: bad"})
        self.assertIn("Partial scores before failure: none", text)
        self.assertIn("SyntaxError: bad", text)

    def _point(self, n, valid, rounds):
        return {"candidates_valid": 0, "candidates_total": 8,
                "repair_valid": valid,
                "repair_rounds_used": rounds,
                "total_latent_positions": 20 * n}

    def test_floor_invalid_even_repaired(self):
        floor = self._point(0, False, None)
        points = {n: self._point(n, False, None)
                  for n in (1, 3, 6, 12)}
        out = pilot.interpret_repair_curve(
            floor, points, self._point(12, False, None))
        self.assertIn("floor_invalid_even_repaired", out["verdict"])
        self.assertFalse(out["floor_valid_after_repair"])
        self.assertFalse(out["curve_readable_as_latent_accumulation"])
        self.assertFalse(out["latent_load_implicated"])

    def test_valid_up_to_count_repaired(self):
        floor = self._point(0, True, 2)
        points = {1: self._point(1, True, 1),
                  3: self._point(3, True, 3),
                  6: self._point(6, False, None),
                  12: self._point(12, False, None)}
        out = pilot.interpret_repair_curve(
            floor, points, self._point(12, True, 4))
        self.assertEqual(out["last_count_valid_after_repair"], 3)
        self.assertEqual(out["floor_repair_rounds_used"], 2)
        self.assertEqual(out["repair_rounds_by_count"]["3"], 3)
        self.assertTrue(out["latent_load_implicated"])
        self.assertTrue(out["curve_readable_as_latent_accumulation"])


class TestBoundedThinkV22(unittest.TestCase):
    def test_unclosed_think_forced_close(self):
        think = pilot.parse_think_stage("grid idea, keep going", 256)
        self.assertFalse(think["think_closed_naturally"])
        self.assertTrue(think["think_forced_close"])
        self.assertTrue(think["think_hit_budget"])
        prefill = pilot.bounded_think_prefill(think["think_text"])
        self.assertTrue(prefill.startswith("<think>\ngrid idea"))
        self.assertIn("\n</think>\n\n```python\ndef solve(n):\n    ",
                      prefill)

    def test_natural_close_discards_tail(self):
        think = pilot.parse_think_stage(
            "plan</think>```python\njunk", 40)
        self.assertTrue(think["think_closed_naturally"])
        self.assertFalse(think["think_forced_close"])
        self.assertEqual(think["think_text"], "plan")
        self.assertNotIn("junk",
                         pilot.bounded_think_prefill(
                             think["think_text"]))

    def test_prefill_strips_nested_tags(self):
        prefill = pilot.bounded_think_prefill(
            "<think>sneaky</think>more")
        self.assertEqual(prefill.count("</think>"), 1)
        self.assertTrue(prefill.endswith(pilot.CODE_PREFILL))

    def _points(self, valids):
        return {n: {"candidates_valid": v, "candidates_total": 8,
                    "valid_rate": v / 8,
                    "total_latent_positions": 20 * n,
                    "best_evaluator": {"valid": v > 0}}
                for n, v in valids.items()}

    def test_floor_invalid_even_bounded_think(self):
        floor = {"candidates_valid": 0, "candidates_total": 8}
        out = pilot.interpret_bounded_think_curve(
            floor, self._points({1: 0, 3: 0, 6: 0, 12: 0}),
            {"candidates_valid": 0, "candidates_total": 8})
        self.assertIn("floor_invalid_even_bounded_think",
                      out["verdict"])
        self.assertFalse(out["floor_valid_bounded_think"])
        self.assertFalse(
            out["curve_readable_as_latent_accumulation"])
        self.assertEqual(out["think_budget_tokens"], 256)

    def test_floor_valid_bounded_think_curve_readable(self):
        floor = {"candidates_valid": 3, "candidates_total": 8}
        out = pilot.interpret_bounded_think_curve(
            floor, self._points({1: 4, 3: 1, 6: 0, 12: 0}),
            {"candidates_valid": 2, "candidates_total": 8})
        self.assertTrue(out["floor_valid_bounded_think"])
        self.assertEqual(out["last_count_with_valid_candidate"], 3)
        self.assertTrue(out["latent_load_implicated"])
        self.assertTrue(out["valid_rate_falls_with_latent_load"])


class TestEasyTaskV23(unittest.TestCase):
    REFERENCE = (
        "import math\n"
        "def solve(n):\n"
        "    k = math.ceil(math.sqrt(n))\n"
        "    return [(((i % k) + 0.5) / k, ((i // k) + 0.5) / k)"
        " for i in range(n)]\n")

    def test_reference_grid_valid(self):
        ev = pilot.evaluate_points(self.REFERENCE)
        self.assertTrue(ev["valid"], ev)
        self.assertEqual(ev["scores"]["1"], 1.0)
        self.assertAlmostEqual(ev["scores"]["5"], 1 / 3)
        self.assertAlmostEqual(ev["scores"]["10"], 0.25)
        self.assertAlmostEqual(ev["scores"]["20"], 0.2)

    def test_coinciding_points_invalid(self):
        ev = pilot.evaluate_points(
            "def solve(n):\n    return [(0.5, 0.5)] * n\n")
        self.assertFalse(ev["valid"])
        self.assertEqual(ev["stage"], "solve(5)")
        self.assertIn("coincide", ev["error"])

    def test_wrong_count_and_outside_invalid(self):
        ev = pilot.evaluate_points(
            "def solve(n):\n    return [(0.5, 0.5)]\n")
        self.assertFalse(ev["valid"])
        ev = pilot.evaluate_points(
            "def solve(n):\n"
            "    return [(i / max(n - 1, 1) * 2, 0.5)"
            " for i in range(n)]\n")
        self.assertFalse(ev["valid"])
        self.assertIn("outside", ev["error"])

    def _points(self, valids):
        return {n: {"candidates_valid": v, "candidates_total": 8,
                    "valid_rate": v / 8,
                    "total_latent_positions": 20 * n,
                    "best_evaluator": {"valid": v > 0,
                                       "scores": {"10": 0.25}}}
                for n, v in valids.items()}

    def test_floor_valid_curve_declines_is_lawful_verdict(self):
        floor = {"candidates_valid": 8, "candidates_total": 8}
        out = pilot.interpret_easy_task_curve(
            floor, self._points({1: 8, 3: 6, 6: 2, 12: 0}),
            {"candidates_valid": 7, "candidates_total": 8})
        self.assertIn("floor_valid_curve_declines", out["verdict"])
        self.assertTrue(out["floor_valid_easy_task"])
        self.assertTrue(
            out["curve_readable_as_latent_accumulation"])
        self.assertTrue(out["latent_load_implicated"])
        self.assertEqual(out["last_count_with_valid_candidate"], 6)
        self.assertIn("task_contract", out)

    def test_floor_invalid_even_easy_task(self):
        floor = {"candidates_valid": 0, "candidates_total": 8}
        out = pilot.interpret_easy_task_curve(
            floor, self._points({1: 0, 3: 0, 6: 0, 12: 0}),
            {"candidates_valid": 0, "candidates_total": 8})
        self.assertIn("floor_invalid_even_easy_task", out["verdict"])
        self.assertFalse(
            out["curve_readable_as_latent_accumulation"])
        self.assertFalse(out["latent_load_implicated"])


class TestInsertionDissectionV24(unittest.TestCase):
    def _pt(self, valid):
        return {"candidates_valid": valid, "candidates_total": 8}

    def _lengths(self, valids):
        return {n: self._pt(v) for n, v in valids.items()}

    def test_slice_agent_cache_keeps_first_tokens(self):
        import dataclasses

        @dataclasses.dataclass
        class FakeAgent:
            cache: list
            prompt_tokens: int = 10

        class FakeTensor:
            def __init__(self, seq):
                self.shape = (1, 2, seq, 4)

            def __getitem__(self, key):
                return FakeTensor(key[2].stop)

        agent = FakeAgent(cache=[(FakeTensor(10), FakeTensor(10))])
        sliced = pilot.slice_agent_cache(agent, 4)
        self.assertEqual(sliced.cache[0][0].shape[2], 4)
        self.assertEqual(agent.cache[0][0].shape[2], 10)

    def test_valid_up_to_length_no_rescue(self):
        out = pilot.interpret_insertion_dissection(
            self._pt(2),
            self._lengths({16: 3, 32: 2, 64: 0, 128: 0, 184: 0}),
            {"mid": self._pt(0), "prefix": self._pt(0),
             "mid_no_relocate": self._pt(0)})
        self.assertIn("valid_up_to_32_cache_tokens", out["verdict"])
        self.assertEqual(out["last_valid_cache_length"], 32)
        self.assertEqual(out["first_invalid_cache_length"], 64)
        self.assertEqual(out["rescuing_variants"], [])

    def test_breaks_at_shortest_cache(self):
        out = pilot.interpret_insertion_dissection(
            self._pt(2),
            self._lengths({16: 0, 32: 0, 184: 0}),
            {"mid": self._pt(0), "prefix": self._pt(0),
             "mid_no_relocate": self._pt(0)})
        self.assertIn("breaks_at_shortest_cache", out["verdict"])
        self.assertIsNone(out["last_valid_cache_length"])

    def test_position_variant_rescues(self):
        out = pilot.interpret_insertion_dissection(
            self._pt(2),
            self._lengths({16: 0, 184: 0}),
            {"mid": self._pt(0), "prefix": self._pt(4),
             "mid_no_relocate": self._pt(0)})
        self.assertIn("position_variant_rescues", out["verdict"])
        self.assertEqual(out["rescuing_variants"], ["prefix"])

    def test_floor_invalid_unreadable(self):
        out = pilot.interpret_insertion_dissection(
            self._pt(0),
            self._lengths({16: 0, 184: 0}),
            {"mid": self._pt(0), "prefix": self._pt(0),
             "mid_no_relocate": self._pt(0)})
        self.assertIn("floor_invalid_dissection_unreadable",
                      out["verdict"])
        self.assertFalse(out["floor_valid"])

    def test_full_length_mid_valid(self):
        out = pilot.interpret_insertion_dissection(
            self._pt(2),
            self._lengths({16: 3, 184: 2}),
            {"mid": self._pt(2), "prefix": self._pt(0),
             "mid_no_relocate": self._pt(0)})
        self.assertIn("full_length_mid_valid", out["verdict"])
        self.assertEqual(out["last_valid_cache_length"], 184)
