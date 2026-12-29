"""Phase 0 pilot v24: cache-insertion dissection.

Run as a Kaggle batch kernel (GPU, internet on for the model download)
or directly:

    python kaggle/pilot_phase0.py --out pilot_phase0_results.json

History: v8 proved the latent loop and budget but the summarizer
degenerated in both cache conditions (raw prompts). v9 added the chat
template; degeneration vanished, but the reasoning model spent the
whole sanity budget inside <think>, novelty separation flipped, and
the KV probe still degenerated with an agent cache inserted while
thinking normally without one.

v10's matrix showed neither prompt-only nor latent cache transfers,
controls clean, and sanity still discussed the plan for 512 tokens;
its 16-token probe was spent on answer preamble in every condition,
including no cache.

v12 found the root cause: config rope_theta read 10000 while the
model's own rotary buffer encodes theta ~1,000,000, so relocated
keys were rotated by wrong angles. Relocating with the model's
inv_freq buffer transferred the planted fact exactly, and every
gate passed for the first time.

v13 made inv_freq relocation the engine default; the prompt-only
cache transferred (v12) but the full 40-step latent cache did not
("for7339520"), and the 12-agent concatenation degenerated. Latent
positions are the remaining suspect.

v14 measured the damage curve: the planted fact survived 1/5/10/20
latent steps and vanished at 40, the prompt segment stayed intact,
and latent key/value norms looked healthy. The break point sits
somewhere in 21-40, measured on one agent and one fact.

v15 tested the production path at the measured safe cap: the
12-agent concatenation at 20 steps wrote a continuation passing the
quality criteria (unique-line ratio 0.791) but the program itself
was syntactically invalid and the evaluator gave no score. The
break point narrowed to 25-30 latent steps for one agent.

v16 tested the accumulation hypothesis and could not reach it: no
point on the 1/3/6/12 curve wrote a valid program, the 12-agent
prompt-only comparator was invalid too, and the no-cache sanity
had only ever passed surface quality, never evaluator validity.
Generation format failed first: 512 tokens with no brake, the
model writing past the end of the code.

v17 repairs the format, then reruns the same curve:

- solve-writing summarizer budget cut 512 -> 256 tokens, tail
  asks for a short complete program (at most 30 lines, no
  docstring or comments) and an immediately closed fence;
- only the first code block is extracted for the evaluator, cut
  at the first closing fence; each point records tokens used and
  whether extraction stopped at the fence or the token limit;
- agent-count curve 1/3/6/12 at cap 20, nested subsets as v16,
  judged by program validity and evaluator scores n=1/5/10/20;
- comparators: no-cache sanity now also judged by evaluator
  validity and score as the floor, plus 12 agents prompt-only;
  if the sanity floor itself is invalid, the verdict says the
  format/model is still broken and the curve cannot be read;
- sanity, latent loop, budget as before; novelty data only. The
  fact probe is not repeated.

v17 kept the format brake (256 tokens, first-block extraction) but
the floor still failed: the prefill "def solve(n):" was continued
on the same line ("def solve(n):import math") and the indented body
after it raised IndentationError; the no-cache sanity wrote a
one-line semicolon program. No curve point was valid, so latent
accumulation still could not be read.

v18 changes only the prefill: it now ends with a newline plus four
spaces, so the model starts inside a legal function body. The v17
brake stays (256 tokens, short program, first-block extraction,
stopped_by recorded). The no-cache sanity floor is judged first;
the curve is read as latent accumulation only if the floor is
evaluator-valid, and the interpretation says so explicitly.

v18 result: the indented prefill fixed syntax (floor and 1 agent
wrote syntactically legal programs, stopped at the fence), but the
floor failed semantically (6 circles for n=5), 3 agents
degenerated, 6/12 broke syntax, prompt-only head was sane. One
greedy shot is exhausted.

v19 samples instead: 8 candidates per point at temperature 0.8
(top-p from config, seeds 0-7 recorded), same v18 format brake,
evaluator judges every candidate (validity, scores n=1/5/10/20)
and picks the best. Points: no-cache floor, curve 1/3/6/12 cap
20 nested subsets, 12 prompt-only comparator, all sampled the
same way. Per point: valid count of 8, best score, winning
program head. Interpretation states whether the floor is valid
under sampling, the last count with a valid candidate, and
whether valid rate / best score falls with total latent
positions; if the floor stays invalid even sampled, that verdict
is stated plainly.

v19 result: floor 0/8 valid even sampled; 6/8 syntactically legal,
failing semantically at solve(5). The empty-think prefill since
v11 forces no-think on a reasoning model.

v20 removes that muzzle: no empty-think prefill, no code prefill,
the model's natural think block is allowed, budget raised to
1024 tokens for think + code, first code block after </think>
extracted for the evaluator, think/total tokens and stopped_by
recorded. Sampling 8 candidates temperature 0.8 seeds 0-7 as
v19; points floor, curve 1/3/6/12 cap 20, 12 prompt-only.
Verdict states plainly if the floor stays 0/8 even with think.

v20 result: floor 0/8 again; every floor candidate spent all 1024
tokens inside an unclosed think block and never reached code.

v21 returns to the v19 no-think base (empty-think prefill, indented
code prefill, 256-token budget, first-block extraction, 8 sampled
candidates temperature 0.8) -- the floor state closest to valid --
and adds the evaluator repair loop SwarmEvolve itself uses: the
best candidate per point gets the evaluator's exact feedback
(failing stage, error, partial scores) as a plain-text turn after
the same agent cache, so latent load stays present every round,
and rewrites the program, up to 4 repair rounds or valid. Each
round records the incoming error, outgoing validity and scores;
repair always restarts from the best-so-far program. Only the best
initial candidate is repaired (GPU time), stated in the JSON.
Verdict states plainly if the floor stays invalid after repair.

v21 result: floor stayed invalid after 4 repair rounds
(floor_invalid_even_repaired); no round improved on the initial
best. Three floor remedies measured failed: sampling, free think,
single-chain repair.

v22 bounds the think instead: stage 1 generates at most 256
think tokens (assistant prefill opens <think>), stage 2 replays
that think text as assistant prefill with a forced </think> and
the indented code-fence prefill, code budget 256. The same agent
cache is inserted in both stages. Sampling 8 candidates
temperature 0.8 seeds 0-7, floor / curve 1/3/6/12 cap 20 /
prompt-only 12 as before. Verdict states plainly if the floor
stays 0/8 even with bounded think.

v22 result: floor 0/8 even with bounded think; 48/48 candidates
hit the 256-token think cap without closing naturally. Four
floor remedies measured failed: sampling, free think, repair
loop, bounded think. The 3B model cannot write a correct
general circle packing in this format.

v23 lowers the evaluator task instead, because the pilot tests
latent cache readability and agent count, not packing skill:
solve(n) returns exactly n distinct points (x, y) inside the
unit square, scored by the minimum pairwise distance (n=1
scores 1.0). A short grid construction is correct. Generation
returns to the v19 no-think base: empty-think prefill, indented
code prefill, 256-token budget, first-block extraction, 8
sampled candidates temperature 0.8. Agent focuses are unchanged
(generic refinement aspects), so only the task changes. If the
floor is valid and validity/score falls with agent count, that
is the first lawful latent-accumulation verdict, stated with
its numbers.

v23 result: the floor was valid for the first time (2/8), but
every cache point collapsed: 1/3/6/12 agents cap 20 all 0/8
failing load, and the 12-agent prompt-only comparator with zero
latent positions also 0/8 failing load. Cache insertion itself
breaks long (256-token) generation, although the v12 short fact
probe read the same kind of cache fine.

v24 dissects that insertion on the v23 easy task, no-think
sampling base, 8 candidates per point:

- no-cache floor as the fixed comparator;
- one prompt-only agent cache sliced to its first 16/32/64/128
  tokens and full length, inserted mid (production path), to
  find the cache length where generation breaks;
- position/order variants at full length: mid (the full-length
  point itself), prefix (cache first at original positions,
  summarizer head prefilled on top), and mid_no_relocate
  (same splice, keys not relocated);
- per variant: cache length, insertion mode, valid of 8,
  failing stages, best score;
- interpretation: last cache length still valid, whether any
  position variant rescues full length, and the mechanism the
  pattern points to.

Results are written as JSON and printed; a failed gate is recorded as
failed, never silently retried into a pass.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import avenia_swarm  # noqa: F401
except ImportError:
    # Kaggle uploads this script alone; fetch the package from the repo.
    import subprocess

    clone = Path("/tmp/Avenia-Swarm")
    if not clone.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/aryarifki/Avenia-Swarm.git", str(clone)],
            check=True,
        )
    sys.path.insert(0, str(clone / "src"))

import numpy as np  # noqa: E402

from avenia_swarm.config import SwarmConfig, SwarmType  # noqa: E402
from avenia_swarm.focuses import agent_prompts, focuses_for  # noqa: E402
from avenia_swarm.novelty import select_novel  # noqa: E402

PROBLEM = (
    "Write a Python function solve(n) that returns exactly n distinct "
    "points (x, y) inside the unit square (0 <= x <= 1, 0 <= y <= 1), "
    "spread as evenly as possible. The evaluator checks the count, "
    "that every point lies inside the square, and that no two points "
    "coincide, and scores the minimum pairwise distance between "
    "points (n=1 scores 1.0). It tests n=1, 5, 10, 20."
)
PARENT = (
    "Current best program:\n```python\n"
    "def solve(n):\n    return [(0.5, 0.5)] * n\n```\n"
    "Evaluator feedback: invalid, points coincide, minimum "
    "pairwise distance 0.\n"
)
TASK_CONTRACT = {
    "task": "distinct points in unit square, maximize minimum "
            "pairwise distance",
    "contract": "solve(n) returns exactly n distinct (x, y) "
                "points with 0 <= x <= 1 and 0 <= y <= 1",
    "score": "minimum pairwise distance; n=1 scores 1.0",
    "tested_n": [1, 5, 10, 20],
    "reference_construction": "ceil(sqrt(n)) x ceil(sqrt(n)) "
                              "grid cell centers, first n points",
    "focus_change": "none: generic refinement aspect focuses "
                    "unchanged, only the evaluator task changed",
}
SECRET = "7319"
WRONG_SECRET = "4820"
PROBE_TAIL = (
    "Question: what is the calibration constant for this problem "
    "instance? Answer with only the number, nothing else."
)
ANSWER_PREFILL = "The calibration constant is"
CODE_PREFILL = "```python\ndef solve(n):\n    "
POSITIVE_TAIL = (
    f"Note: the calibration constant for this problem instance is "
    f"{SECRET}.\n{PROBE_TAIL}"
)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(1.0 - (a @ b) / denom) if denom else 1.0


def secret_prompt(fact: str) -> str:
    return (
        f"{PROBLEM}\n\n{PARENT}\n"
        f"Note for your reasoning only: the calibration constant for this "
        f"problem instance is {fact}. Keep it in mind."
    )


CURVE_STEPS = (20, 25, 30, 35, 40)
CAP_STEPS = 20


def probe_variants(latent_steps: int = 40) -> list[dict]:
    """v15 break-point refinement: the fact agent's cache sliced to
    prompt + N latent positions for N in CURVE_STEPS (20 and 40 are
    repeat anchors from v14; 25/30/35 narrow the break point),
    the prompt-only-after-latent cut, plus the two controls.

    ``slice_steps`` is how many latent positions of the full agent's
    cache are kept."""
    steps = [n for n in CURVE_STEPS if n <= latent_steps]
    if latent_steps not in steps:
        steps.append(latent_steps)
    variants = [
        {"name": f"steps_{n}", "fact": SECRET, "slice_steps": n,
         "insertion": "mid"}
        for n in steps
    ]
    variants.append({"name": "prompt_only_after_latent", "fact": SECRET,
                     "slice_steps": 0, "after_latent": True,
                     "insertion": "mid"})
    variants.append({"name": "no_cache", "fact": None,
                     "slice_steps": None, "insertion": "mid"})
    variants.append({"name": "positive_plain", "fact": None,
                     "slice_steps": None, "insertion": "mid",
                     "fact_in_prompt": True})
    return variants


def slice_agent_cache(agent, keep_tokens: int):
    """Copy of an AgentResult whose per-layer cache keeps only the
    first ``keep_tokens`` sequence positions (prompt + kept latent
    steps). The original agent is untouched."""
    import dataclasses

    cache = [(k[:, :, :keep_tokens, :], v[:, :, :keep_tokens, :])
             for k, v in agent.cache]
    return dataclasses.replace(agent, cache=cache)


def _segment_norm(tensor, start: int, end: int) -> float | None:
    """Mean per-position vector norm over sequence [start, end),
    averaged over batch and kv heads; None for an empty segment."""
    if end <= start:
        return None
    if hasattr(tensor, "detach"):
        arr = tensor.detach().float().cpu().numpy()
    else:
        arr = np.asarray(tensor, dtype=np.float64)
    seg = arr[:, :, start:end, :]
    return float(np.linalg.norm(seg, axis=-1).mean())


def cache_segment_norms(agent) -> dict:
    """Key/value norm statistics for the prompt segment vs the latent
    segment of one agent cache, averaged over layers. Explanatory
    data for the damage curve: latent positions whose keys/values sit
    far outside the prompt distribution can hijack attention."""
    prompt_end = int(agent.prompt_tokens)
    total = int(agent.cache[0][0].shape[2])
    out = {"prompt_tokens": prompt_end, "cache_tokens": total,
           "latent_tokens": total - prompt_end}
    for label, idx in (("key", 0), ("value", 1)):
        for seg, (a, b) in (("prompt", (0, prompt_end)),
                            ("latent", (prompt_end, total))):
            vals = [_segment_norm(layer[idx], a, b)
                    for layer in agent.cache]
            vals = [v for v in vals if v is not None]
            out[f"{label}_{seg}_norm_mean"] = (
                float(np.mean(vals)) if vals else None)
    return out


def interpret_curve(found: dict[str, bool]) -> dict:
    """First step where the fact vanishes, damage shape, and the
    prompt-only-after-latent verdict, with the remedy each implies."""
    if found.get("no_cache"):
        return {"verdict": "probe_leaks: the true fact appeared with "
                           "no cache, so recall elsewhere proves nothing"}
    if not found.get("positive_plain"):
        return {"verdict": "prefill_or_model: fact in the summarizer "
                           "prompt did not surface; curve proves nothing"}
    curve = {int(name.split("_")[1]): hit
             for name, hit in found.items()
             if name.startswith("steps_")}
    steps = sorted(curve)
    first_miss = next((n for n in steps if not curve[n]), None)
    prompt_after = bool(found.get("prompt_only_after_latent"))
    if first_miss is None:
        shape = "no_damage: fact survives every latent step count"
        remedy = ("latent cache is readable; v13 failure needs "
                  "another explanation (multi-agent scale?)")
    elif first_miss == steps[0]:
        shape = "prompt_segment_broken: even step 0 misses"
        remedy = "recheck relocation/framing before blaming latent"
    elif first_miss == 1:
        shape = "immediate: a single latent position breaks recall"
        remedy = ("normalize latent keys/values into the prompt "
                  "distribution, or carry prompt cache only and "
                  "inject latent results another way")
    else:
        shape = (f"gradual: fact survives up to "
                 f"{steps[steps.index(first_miss) - 1]} steps, "
                 f"gone at {first_miss}")
        remedy = ("cap latent steps below the break point, or "
                  "normalize latent keys/values")
    return {
        "verdict": shape,
        "first_miss_step": first_miss,
        "curve": {str(n): curve[n] for n in steps},
        "prompt_only_after_latent_hit": prompt_after,
        "prompt_segment_intact": prompt_after,
        "remedy": remedy,
    }


def interpret_production(concat_pass: bool, evaluator: dict,
                         curve: dict) -> dict:
    """Production verdict for the 20-step cap: whether the 12-agent
    concatenation wrote sane code, the narrowed break-point interval
    from the combined v14+v15 curve, and whether cap 20 earns a
    provisional default. One agent/one fact caveat stays attached."""
    points = {int(k): bool(v) for k, v in curve.get("curve", {}).items()}
    hits = [n for n, hit in sorted(points.items()) if hit]
    misses = [n for n, hit in sorted(points.items()) if not hit]
    last_hit = max(hits) if hits else None
    first_miss = min(misses) if misses else None
    if concat_pass:
        verdict = (
            f"cap{CAP_STEPS}_production_sane: 12-agent concatenation "
            f"at {CAP_STEPS} latent steps wrote a sane solve"
        )
    else:
        verdict = (
            f"cap{CAP_STEPS}_production_degenerate: concatenation at "
            f"{CAP_STEPS} latent steps still does not write sane code; "
            "multi-agent scale itself is now a suspect"
        )
    return {
        "verdict": verdict,
        "concat_pass": bool(concat_pass),
        "evaluator_valid": bool(evaluator.get("valid")),
        "evaluator_score_n10": evaluator.get("score_n10"),
        "break_point_interval": [last_hit, first_miss],
        "cap20_provisional_default": bool(
            concat_pass and points.get(CAP_STEPS)),
        "caveat": ("break point measured on one agent and one fact; "
                   "cap 20 is the measured safe bound, not universal"),
    }


AGENT_CURVE_COUNTS = (1, 3, 6, 12)


def nested_subset_order(agent_focus: list) -> list[int]:
    """Round-robin agent order across focuses (first-seen focus
    order), so nested subsets 1 subset 3 subset 6 subset 12 stay
    focus-balanced and only the agent count changes along the
    curve. Agents are built focus-major (4 per focus), so a plain
    prefix would make small subsets single-focus."""
    focuses = list(dict.fromkeys(agent_focus))
    by_focus = {f: [i for i, x in enumerate(agent_focus) if x == f]
                for f in focuses}
    order = []
    depth = 0
    while len(order) < len(agent_focus):
        for f in focuses:
            if depth < len(by_focus[f]):
                order.append(by_focus[f][depth])
        depth += 1
    return order


def interpret_agent_curve(points: dict, prompt_only_valid: bool,
                          sanity_pass: bool) -> dict:
    """Agent-count curve verdict. ``points`` maps agent count (int)
    to {"valid": bool, "total_latent_positions": int, ...}. The
    headline is the largest count whose program the evaluator
    accepts; whether validity tracks total latent positions, and
    the remedy that implies, follow from the pattern plus the
    12-agent prompt-only comparator."""
    counts = sorted(points)
    valid_counts = [n for n in counts if points[n].get("valid")]
    last_valid = max(valid_counts) if valid_counts else None
    first_invalid = next(
        (n for n in counts if not points[n].get("valid")), None)
    monotonic = all(
        points[n].get("valid") for n in counts
        if first_invalid is None or n < first_invalid)
    if not sanity_pass:
        verdict = ("summarizer_broken: no-cache sanity failed, "
                   "curve proves nothing")
        remedy = "fix the summarizer path before blaming agents"
    elif last_valid is None:
        verdict = ("no_valid_point: even one agent at cap "
                   f"{CAP_STEPS} does not yield a valid program")
        remedy = ("generation/format problem before accumulation; "
                  "shorten generation or stop at the code fence")
    elif first_invalid is None:
        verdict = (f"all_valid: {counts[-1]} agents at cap "
                   f"{CAP_STEPS} still write a valid program; v15 "
                   "invalidity was not reproduced")
        remedy = "scale agents or steps until validity breaks"
    else:
        verdict = (f"valid_up_to_{last_valid}_agents: program valid "
                   f"at {last_valid} agents "
                   f"({points[last_valid]['total_latent_positions']} "
                   f"latent positions), invalid from "
                   f"{first_invalid} agents "
                   f"({points[first_invalid]['total_latent_positions']} "
                   "latent positions)")
        remedy = ("cap agents per summarizer at the last valid "
                  "count, cut steps per agent as count grows so "
                  "total latent positions stay in budget, or use "
                  "hierarchical summarizers")
    return {
        "verdict": verdict,
        "last_valid_agents": last_valid,
        "first_invalid_agents": first_invalid,
        "validity_monotonic": bool(monotonic),
        "valid_by_count": {str(n): bool(points[n].get("valid"))
                           for n in counts},
        "total_latent_positions_by_count": {
            str(n): points[n].get("total_latent_positions")
            for n in counts},
        "prompt_only_12_valid": bool(prompt_only_valid),
        "latent_load_implicated": bool(
            prompt_only_valid and first_invalid is not None),
        "remedy": remedy,
        "caveat": ("one run, one problem, greedy seed 0; the last "
                   "valid count is measured, not universal"),
    }


def code_continuation_quality(text: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    unique_ratio = len(set(lines)) / len(lines) if lines else 0.0
    has_return = "return" in text
    has_indented_body = any(
        ln[:1] in (" ", "\t") and ln.strip()
        for ln in text.splitlines()
    )
    return {
        "pass": bool(has_return and has_indented_body
                     and unique_ratio > 0.5),
        "has_return": has_return,
        "has_indented_body": has_indented_body,
        "unique_line_ratio": unique_ratio,
    }


SOLVE_MAX_NEW_TOKENS = 256


def extract_code_block(prefill: str, continuation: str,
                       new_tokens: int,
                       budget: int = SOLVE_MAX_NEW_TOKENS) -> dict:
    """First code block from the code-fence prefill plus
    continuation, cut at the first closing fence. Records how
    extraction stopped: at the fence, at the token limit with no
    fence emitted, or generation ended without a fence."""
    text = prefill + continuation
    if text.startswith("```python"):
        text = text[len("```python"):]
    fence = text.find("```")
    if fence != -1:
        program = text[:fence]
        stopped_by = "fence"
    else:
        program = text
        stopped_by = ("token_limit" if new_tokens >= budget
                      else "ended_without_fence")
    return {
        "program": program.strip() + "\n",
        "stopped_by": stopped_by,
        "fence_emitted": fence != -1,
        "new_tokens": int(new_tokens),
        "token_budget": int(budget),
    }


def extract_program(prefill: str, continuation: str) -> str:
    """Program text from the code-fence prefill plus continuation,
    cut at the closing fence if the model emitted one."""
    return extract_code_block(prefill, continuation, 0)["program"]


def interpret_agent_curve_v17(points: dict, prompt_only_valid: bool,
                              sanity_valid: bool) -> dict:
    """v17 verdict with the no-cache sanity judged by evaluator
    validity as the floor. If the floor itself is invalid, the
    format/model is still broken and the curve cannot be read as
    latent accumulation, whatever the points say."""
    base = interpret_agent_curve(
        points, prompt_only_valid=prompt_only_valid,
        sanity_pass=sanity_valid)
    base["sanity_floor_valid"] = bool(sanity_valid)
    if not sanity_valid:
        base["verdict"] = (
            "format_or_model_floor_invalid: even the no-cache "
            "sanity program is not evaluator-valid after the "
            "format repair, so the agent curve cannot be read "
            "as latent accumulation")
        base["remedy"] = ("fix generation format/model path until "
                          "the no-cache floor writes a valid "
                          "program, then rerun the curve")
        base["latent_load_implicated"] = False
    return base


def interpret_agent_curve_v18(points: dict, prompt_only_valid: bool,
                              sanity_valid: bool) -> dict:
    """v18 verdict: same floor logic as v17, stated as a gate on
    reading the curve. The agent curve counts as latent
    accumulation evidence only when the no-cache sanity floor is
    evaluator-valid; otherwise it is recorded but not readable."""
    out = interpret_agent_curve_v17(
        points, prompt_only_valid=prompt_only_valid,
        sanity_valid=sanity_valid)
    out["curve_readable_as_latent_accumulation"] = bool(sanity_valid)
    if not sanity_valid:
        out["curve_reading"] = (
            "not_readable: sanity floor invalid, curve points are "
            "recorded but prove nothing about latent accumulation")
    else:
        out["curve_reading"] = (
            "readable: sanity floor valid, curve validity tracks "
            "agent count / total latent positions")
    return out


SAMPLE_CANDIDATES = 8
SAMPLE_TEMPERATURE = 0.8
SAMPLE_SEEDS = tuple(range(SAMPLE_CANDIDATES))


def _candidate_rank(candidate: dict) -> tuple:
    """Rank: valid first, then total evaluator score, then how
    far an invalid program got (load < solve(1) < ... < solve(20)),
    then partial scores. Higher is better."""
    ev = candidate.get("evaluator", {})
    scores = ev.get("scores", {}) or {}
    total = float(sum(scores.values()))
    stage = str(ev.get("stage", ""))
    depth = {"load": 0, "solve(1)": 1, "solve(5)": 2,
             "solve(10)": 3, "solve(20)": 4}.get(stage, 5 if ev.get("valid") else 0)
    return (bool(ev.get("valid")), total, depth)


def select_best_candidate(candidates: list[dict]) -> dict:
    """Evaluator's pick: highest rank, earliest seed on ties."""
    best = None
    for cand in candidates:
        if best is None or _candidate_rank(cand) > _candidate_rank(best):
            best = cand
    return best


def summarize_candidates(candidates: list[dict]) -> dict:
    best = select_best_candidate(candidates)
    valid = [c for c in candidates if c.get("evaluator", {}).get("valid")]
    return {
        "candidates_total": len(candidates),
        "candidates_valid": len(valid),
        "valid_rate": (len(valid) / len(candidates)) if candidates else 0.0,
        "best_seed": best.get("seed") if best else None,
        "best_evaluator": best.get("evaluator") if best else None,
        "best_program_head": best.get("program_head") if best else None,
        "best_stopped_by": best.get("stopped_by") if best else None,
        "best_new_tokens": best.get("new_tokens") if best else None,
        "best_think_tokens": best.get("think_tokens") if best else None,
        "candidates": candidates,
    }


def interpret_sampling_curve(floor: dict, points: dict,
                             prompt_only: dict) -> dict:
    """v19 verdict. floor/points/prompt_only carry candidates_valid,
    candidates_total, best_evaluator; points keyed by agent count
    with total_latent_positions."""
    floor_valid = floor.get("candidates_valid", 0) > 0
    counts = sorted(points)
    with_valid = [n for n in counts
                  if points[n].get("candidates_valid", 0) > 0]
    last_valid = max(with_valid) if with_valid else None
    rates = {str(n): points[n].get("valid_rate") for n in counts}
    best_scores = {
        str(n): (points[n].get("best_evaluator") or {}).get("scores")
        for n in counts}
    rate_falls = bool(
        counts and rates[str(counts[0])] is not None
        and rates[str(counts[-1])] is not None
        and rates[str(counts[-1])] < rates[str(counts[0])])
    if not floor_valid:
        verdict = ("floor_invalid_even_sampled: no-cache floor wrote "
                   f"0/{floor.get('candidates_total')} valid programs "
                   "under sampling; model/format path still broken, "
                   "curve not readable as latent accumulation")
        remedy = ("fix model/format (stronger model, repair loop, "
                  "or different decoding) until the sampled floor "
                  "is valid, then rerun")
    elif last_valid is None:
        verdict = ("floor_valid_curve_invalid: sampled floor valid "
                   "but no agent count produced a valid candidate; "
                   "agent cache load breaks generation immediately")
        remedy = ("cap agents per summarizer below 1 is impossible; "
                  "reduce latent steps per agent or repair loop")
    elif last_valid == counts[-1]:
        verdict = (f"all_counts_have_valid: sampled candidates valid "
                   f"up to {last_valid} agents; evaluator selection "
                   "rescues the curve")
        remedy = "scale agents/steps, then iterate evolution rounds"
    else:
        verdict = (f"valid_up_to_{last_valid}_agents_sampled: valid "
                   f"candidates up to {last_valid} agents, none "
                   "beyond; latent load implicated under sampling")
        remedy = ("cap agents per summarizer at last valid count, "
                  "cut steps as count grows, or hierarchical "
                  "summarizers; evaluator selection per round")
    return {
        "verdict": verdict,
        "floor_valid_sampled": bool(floor_valid),
        "floor_valid_count": floor.get("candidates_valid"),
        "floor_candidates_total": floor.get("candidates_total"),
        "last_count_with_valid_candidate": last_valid,
        "valid_rate_by_count": rates,
        "best_scores_by_count": best_scores,
        "valid_rate_falls_with_latent_load": rate_falls,
        "total_latent_positions_by_count": {
            str(n): points[n].get("total_latent_positions")
            for n in counts},
        "prompt_only_12_valid_count": prompt_only.get("candidates_valid"),
        "prompt_only_12_candidates_total": prompt_only.get("candidates_total"),
        "curve_readable_as_latent_accumulation": bool(floor_valid),
        "latent_load_implicated": bool(
            floor_valid and last_valid is not None
            and last_valid < counts[-1]
            and prompt_only.get("candidates_valid", 0) > 0),
        "remedy": remedy,
        "caveat": ("8 candidates/point, temperature 0.8, one problem; "
                   "rates are measured, not universal"),
    }


THINK_MAX_NEW_TOKENS = 1024


def extract_think_code(continuation: str, new_tokens: int,
                       budget: int = THINK_MAX_NEW_TOKENS) -> dict:
    """v20: split natural think block from the answer, extract the
    first code block after </think> for the evaluator."""
    think_closed = "</think>" in continuation
    if think_closed:
        think_text, answer = continuation.split("</think>", 1)
        think_text = think_text.replace("<think>", "", 1)
    else:
        think_text, answer = continuation, ""
    program = ""
    fence_emitted = False
    stopped_by = None
    if think_closed:
        start = answer.find("```")
        if start != -1:
            rest = answer[start + 3:]
            if rest.startswith("python"):
                rest = rest[len("python"):]
            end = rest.find("```")
            if end != -1:
                program = rest[:end]
                fence_emitted = True
                stopped_by = "fence"
            else:
                program = rest
        else:
            program = answer
        if stopped_by is None:
            stopped_by = ("token_limit" if new_tokens >= budget
                          else "ended_without_fence")
    else:
        stopped_by = ("think_unclosed_token_limit"
                      if new_tokens >= budget else "think_unclosed")
    return {
        "program": program.strip() + "\n" if program.strip() else "",
        "think_present": "<think>" in continuation or think_closed,
        "think_closed": think_closed,
        "think_chars": len(think_text.strip()),
        "think_head": think_text.strip()[:1000],
        "stopped_by": stopped_by,
        "fence_emitted": fence_emitted,
        "new_tokens": int(new_tokens),
        "token_budget": int(budget),
    }


def interpret_thinking_curve(floor: dict, points: dict,
                             prompt_only: dict) -> dict:
    """v20 verdict: sampling-curve logic, floor judged with think
    allowed; 0/8 floor stated plainly."""
    out = interpret_sampling_curve(floor, points, prompt_only)
    out["thinking_allowed"] = True
    out["floor_valid_with_think"] = out["floor_valid_sampled"]
    if not out["floor_valid_sampled"]:
        out["verdict"] = (
            "floor_invalid_even_with_think: no-cache floor wrote "
            f"0/{floor.get('candidates_total')} valid programs "
            "with thinking allowed and sampling; curve not "
            "readable as latent accumulation")
        out["remedy"] = ("repair loop with evaluator feedback, "
                         "stronger model, or different decoding "
                         "until the thinking floor is valid, then "
                         "rerun the curve")
    out["caveat"] = ("8 candidates/point, temperature 0.8, "
                     "thinking allowed, 1024-token budget, one "
                     "problem; rates are measured, not universal")
    return out


REPAIR_ROUNDS = 4
REPAIR_SEED_BASE = 100


def repair_feedback(program: str, evaluator: dict) -> str:
    """Exact evaluator feedback as a plain-text tail turn: the
    failing stage, the error verbatim, partial scores, then the
    rewrite instruction. The evaluator's requirements are restated
    because they are the contract the error refers to."""
    scores = evaluator.get("scores") or {}
    score_text = (", ".join(f"n={n}: {v:.4f}"
                            for n, v in sorted(scores.items(),
                                               key=lambda kv: int(kv[0])))
                  if scores else "none")
    return (
        "Your previous program:\n```python\n"
        f"{program}```\n"
        "Evaluator feedback: INVALID. "
        f"Failing stage: {evaluator.get('stage', 'unknown')}. "
        f"Error: {evaluator.get('error', 'unknown')}. "
        f"Partial scores before failure: {score_text}.\n"
        "The evaluator requires: solve(n) returns exactly n "
        "circles (x, y, r), all radii equal, every circle fully "
        "inside the unit square (r <= x <= 1-r, r <= y <= 1-r), "
        "and no two circles overlapping (center distance >= 2r). "
        "It tests n=1, 5, 10, 20 and scores the sum of radii.\n"
        "Rewrite the complete program fixing this exact failure. "
        "Keep it short: at most 30 lines, no docstring, no "
        "comments, and close the fence immediately after the "
        "function."
    )


def interpret_repair_curve(floor: dict, points: dict,
                           prompt_only: dict) -> dict:
    """v21 verdict. Each point carries repair_valid (valid after
    the repair loop), repair_rounds_used (0 if the initial best
    was already valid, None if never valid), initial
    candidates_valid, total_latent_positions."""
    floor_valid = bool(floor.get("repair_valid"))
    counts = sorted(points)
    with_valid = [n for n in counts if points[n].get("repair_valid")]
    last_valid = max(with_valid) if with_valid else None
    rounds = {str(n): points[n].get("repair_rounds_used")
              for n in counts}
    if not floor_valid:
        verdict = ("floor_invalid_even_repaired: no-cache floor "
                   "stayed invalid after "
                   f"{REPAIR_ROUNDS} evaluator repair rounds; "
                   "model path still broken, curve not readable "
                   "as latent accumulation")
        remedy = ("stronger model or bounded-think decoding "
                  "until the repaired floor is valid, then rerun")
    elif last_valid is None:
        verdict = ("floor_valid_curve_invalid_repaired: repaired "
                   "floor valid but no agent count reached valid "
                   "even after repair; agent cache load breaks "
                   "generation and repair alike")
        remedy = ("reduce latent steps per agent below cap 20 "
                  "or hierarchical summarizers")
    elif last_valid == counts[-1]:
        verdict = (f"all_counts_valid_after_repair: every count "
                   f"up to {last_valid} agents reached a valid "
                   "program through evaluator repair")
        remedy = "scale agents/steps, then iterate evolution rounds"
    else:
        verdict = (f"valid_up_to_{last_valid}_agents_repaired: "
                   f"repair reached valid up to {last_valid} "
                   "agents, not beyond; latent load implicated "
                   "under repair")
        remedy = ("cap agents per summarizer at last valid "
                  "count, cut steps as count grows, or "
                  "hierarchical summarizers")
    return {
        "verdict": verdict,
        "floor_valid_after_repair": floor_valid,
        "floor_initial_valid_count": floor.get("candidates_valid"),
        "floor_repair_rounds_used": floor.get("repair_rounds_used"),
        "last_count_valid_after_repair": last_valid,
        "valid_after_repair_by_count": {
            str(n): bool(points[n].get("repair_valid"))
            for n in counts},
        "repair_rounds_by_count": rounds,
        "initial_valid_count_by_count": {
            str(n): points[n].get("candidates_valid")
            for n in counts},
        "total_latent_positions_by_count": {
            str(n): points[n].get("total_latent_positions")
            for n in counts},
        "prompt_only_12_valid_after_repair": bool(
            prompt_only.get("repair_valid")),
        "prompt_only_12_repair_rounds_used": prompt_only.get(
            "repair_rounds_used"),
        "curve_readable_as_latent_accumulation": bool(floor_valid),
        "latent_load_implicated": bool(
            floor_valid and last_valid is not None
            and last_valid < counts[-1]
            and prompt_only.get("repair_valid")),
        "remedy": remedy,
        "caveat": ("repair chain starts from the single best of "
                   "8 sampled candidates per point, temperature "
                   "0.8, one problem; rounds measured, not "
                   "universal"),
    }


THINK_BUDGET_TOKENS = 256
CODE_BUDGET_TOKENS = 256
THINK_OPEN_PREFILL = "<think>\n"


def parse_think_stage(text: str, new_tokens: int,
                      budget: int = THINK_BUDGET_TOKENS) -> dict:
    """v22 stage 1: think text generated under a hard token cap.
    Anything after a natural </think> is discarded; stage 2
    always forces the close and the code fence, so code is
    written in stage 2 whatever stage 1 did."""
    closed = "</think>" in text
    think = text.split("</think>", 1)[0] if closed else text
    think = think.replace("<think>", "", 1)
    return {
        "think_text": think.strip(),
        "think_closed_naturally": bool(closed),
        "think_forced_close": not closed,
        "think_tokens": int(new_tokens),
        "think_token_budget": int(budget),
        "think_hit_budget": bool(new_tokens >= budget),
        "think_chars": len(think.strip()),
        "think_head": think.strip()[:1000],
    }


def bounded_think_prefill(think_text: str) -> str:
    """v22 stage 2 assistant prefill: replay the bounded think,
    force its close, then the indented code fence, so decoding
    must write the function body."""
    clean = think_text.replace("</think>", "").replace(
        "<think>", "").strip()
    return f"<think>\n{clean}\n</think>\n\n{CODE_PREFILL}"


def interpret_bounded_think_curve(floor: dict, points: dict,
                                  prompt_only: dict) -> dict:
    """v22 verdict: sampling-curve logic, floor judged under
    bounded think + forced code; 0/8 floor stated plainly."""
    out = interpret_sampling_curve(floor, points, prompt_only)
    out["bounded_think"] = True
    out["think_budget_tokens"] = THINK_BUDGET_TOKENS
    out["code_budget_tokens"] = CODE_BUDGET_TOKENS
    out["floor_valid_bounded_think"] = out["floor_valid_sampled"]
    if not out["floor_valid_sampled"]:
        out["verdict"] = (
            "floor_invalid_even_bounded_think: no-cache floor "
            f"wrote 0/{floor.get('candidates_total')} valid "
            "programs with think capped at "
            f"{THINK_BUDGET_TOKENS} tokens then forced code; "
            "curve not readable as latent accumulation")
        out["remedy"] = ("stronger model, easier evaluator task, "
                         "or different decoding until the "
                         "bounded-think floor is valid, then "
                         "rerun the curve")
    out["caveat"] = ("8 candidates/point, temperature 0.8, "
                     "think capped 256 tokens then forced code "
                     "256 tokens, one problem; rates are "
                     "measured, not universal")
    return out


def evaluate_packing(source: str, ns=(1, 5, 10, 20)) -> dict:
    """Deterministic circle-packing evaluator, recorded as data.

    solve(n) must return n (x, y, r) equal circles inside the unit
    square, pairwise non-overlapping; score is the sum of radii.
    Any failure is reported, never raised into the pilot."""
    import math

    namespace: dict = {}
    try:
        exec(compile(source, "<summarizer>", "exec"), namespace)
        solve = namespace["solve"]
    except Exception as exc:  # noqa: BLE001 - evaluator reports, not raises
        return {"valid": False, "stage": "load",
                "error": f"{type(exc).__name__}: {exc}"}
    scores = {}
    for n in ns:
        try:
            circles = [(float(x), float(y), float(r))
                       for x, y, r in solve(n)]
        except Exception as exc:  # noqa: BLE001
            return {"valid": False, "stage": f"solve({n})",
                    "error": f"{type(exc).__name__}: {exc}",
                    "scores": scores}
        if len(circles) != n:
            return {"valid": False, "stage": f"solve({n})",
                    "error": f"returned {len(circles)} circles",
                    "scores": scores}
        radii = [r for _, _, r in circles]
        if max(radii) - min(radii) > 1e-6:
            return {"valid": False, "stage": f"solve({n})",
                    "error": "radii not equal", "scores": scores}
        for x, y, r in circles:
            if r <= 0 or x - r < -1e-9 or x + r > 1 + 1e-9 \
                    or y - r < -1e-9 or y + r > 1 + 1e-9:
                return {"valid": False, "stage": f"solve({n})",
                        "error": "circle outside unit square",
                        "scores": scores}
        for (x1, y1, r1), (x2, y2, r2) in itertools.combinations(circles, 2):
            if math.hypot(x1 - x2, y1 - y2) < r1 + r2 - 1e-9:
                return {"valid": False, "stage": f"solve({n})",
                        "error": "circles overlap", "scores": scores}
        scores[str(n)] = sum(radii)
    return {"valid": True, "scores": scores,
            "score_n10": scores.get("10")}


def evaluate_points(source: str, ns=(1, 5, 10, 20)) -> dict:
    """v23 deterministic evaluator, recorded as data.

    solve(n) must return exactly n distinct (x, y) points inside
    the unit square; score is the minimum pairwise distance
    (n=1 scores 1.0). Any failure is reported, never raised."""
    import math

    namespace: dict = {}
    try:
        exec(compile(source, "<summarizer>", "exec"), namespace)
        solve = namespace["solve"]
    except Exception as exc:  # noqa: BLE001
        return {"valid": False, "stage": "load",
                "error": f"{type(exc).__name__}: {exc}"}
    scores = {}
    for n in ns:
        try:
            points = [(float(x), float(y)) for x, y in solve(n)]
        except Exception as exc:  # noqa: BLE001
            return {"valid": False, "stage": f"solve({n})",
                    "error": f"{type(exc).__name__}: {exc}",
                    "scores": scores}
        if len(points) != n:
            return {"valid": False, "stage": f"solve({n})",
                    "error": f"returned {len(points)} points",
                    "scores": scores}
        for x, y in points:
            if not (math.isfinite(x) and math.isfinite(y)) \
                    or x < -1e-9 or x > 1 + 1e-9 \
                    or y < -1e-9 or y > 1 + 1e-9:
                return {"valid": False, "stage": f"solve({n})",
                        "error": "point outside unit square",
                        "scores": scores}
        if n == 1:
            scores[str(n)] = 1.0
            continue
        min_dist = min(
            math.hypot(x1 - x2, y1 - y2)
            for (x1, y1), (x2, y2) in itertools.combinations(points, 2))
        if min_dist <= 1e-9:
            return {"valid": False, "stage": f"solve({n})",
                    "error": "points coincide", "scores": scores}
        scores[str(n)] = min_dist
    return {"valid": True, "scores": scores,
            "score_n10": scores.get("10")}


def interpret_easy_task_curve(floor: dict, points: dict,
                              prompt_only: dict) -> dict:
    """v23 verdict: sampling-curve logic on the easier task. A
    valid floor plus falling validity is the first lawful
    latent-accumulation verdict, stated with its numbers."""
    out = interpret_sampling_curve(floor, points, prompt_only)
    out["task_contract"] = TASK_CONTRACT
    out["floor_valid_easy_task"] = out["floor_valid_sampled"]
    counts = sorted(points)
    rates = out["valid_rate_by_count"]
    prompt_rate = None
    if prompt_only.get("candidates_total"):
        prompt_rate = (prompt_only.get("candidates_valid", 0)
                       / prompt_only["candidates_total"])
    out["prompt_only_12_valid_rate"] = prompt_rate
    if not out["floor_valid_sampled"]:
        out["verdict"] = (
            "floor_invalid_even_easy_task: no-cache floor wrote "
            f"0/{floor.get('candidates_total')} valid programs "
            "even on the grid-points task; generation path "
            "itself is broken, curve not readable")
        out["remedy"] = ("inspect floor programs; the task is "
                         "no longer the suspect")
    elif out["valid_rate_falls_with_latent_load"]:
        out["latent_load_implicated"] = bool(
            prompt_rate is not None
            and rates[str(counts[-1])] < prompt_rate)
        out["verdict"] = (
            "floor_valid_curve_declines: floor "
            f"{floor.get('candidates_valid')}/"
            f"{floor.get('candidates_total')} valid, valid rate "
            + ", ".join(f"{n} agents {rates[str(n)]:.3f}"
                        for n in counts)
            + f", prompt-only 12 rate {prompt_rate}; first "
            "lawful latent-accumulation reading")
        out["remedy"] = ("cap agents per summarizer where the "
                         "rate breaks, cut steps as count grows, "
                         "or hierarchical summarizers")
    out["caveat"] = ("8 candidates/point, temperature 0.8, "
                     "easier grid-points task, no-think base; "
                     "rates measured, not universal")
    return out


CACHE_LENGTHS = (16, 32, 64, 128)
INSERTION_VARIANTS = ("mid", "prefix", "mid_no_relocate")


def interpret_insertion_dissection(floor: dict, lengths: dict,
                                   variants: dict) -> dict:
    """v24 verdict. ``lengths`` maps inserted cache length (int,
    mid insertion, one prompt-only agent) to a candidate summary;
    ``variants`` maps insertion mode at full length to the same.
    Headline: last length still valid, whether a position variant
    rescues full length, mechanism the pattern points to."""
    floor_valid = floor.get("candidates_valid", 0) > 0
    ordered = sorted(lengths)
    valid_lengths = [n for n in ordered
                     if lengths[n].get("candidates_valid", 0) > 0]
    last_valid_length = max(valid_lengths) if valid_lengths else None
    first_invalid_length = next(
        (n for n in ordered
         if lengths[n].get("candidates_valid", 0) == 0), None)
    rescuers = [name for name, pt in variants.items()
                if name != "mid"
                and pt.get("candidates_valid", 0) > 0]
    full_valid = variants.get("mid", {}).get(
        "candidates_valid", 0) > 0
    if not floor_valid:
        verdict = ("floor_invalid_dissection_unreadable: no-cache "
                   f"floor 0/{floor.get('candidates_total')} valid "
                   "this run, insertion points prove nothing")
        mechanism = "floor itself; rerun before dissecting"
        remedy = "rerun; floor was 2/8 in v23"
    elif full_valid:
        verdict = ("full_length_mid_valid: one full prompt-only "
                   "agent cache inserted mid wrote valid programs "
                   "this run; v23 single-agent collapse not "
                   "reproduced at prompt-only length")
        mechanism = ("latent positions or multi-agent scale, "
                     "not prompt-cache insertion alone")
        remedy = ("add latent steps back in slices on the easy "
                  "task to find where validity breaks")
    elif rescuers:
        verdict = ("position_variant_rescues: full-length mid "
                   "invalid but " + ", ".join(rescuers)
                   + " valid; insertion position/relocation is "
                   "the mechanism")
        mechanism = ("splice position or key relocation at "
                     "full length, not cache content length")
        remedy = ("adopt the rescuing insertion mode as the "
                  "production path and rerun the agent curve")
    elif last_valid_length is None:
        verdict = ("breaks_at_shortest_cache: even "
                   f"{ordered[0]} inserted cache tokens break "
                   "generation and no position variant rescues; "
                   "insertion mechanics, not length or content")
        mechanism = ("position_ids/relocation/framing of the "
                     "splice itself")
        remedy = ("audit tail position_ids and relocated key "
                  "angles against a natively prefilled cache of "
                  "the same tokens")
    else:
        verdict = (f"valid_up_to_{last_valid_length}_cache_tokens: "
                   "generation survives inserted cache up to "
                   f"{last_valid_length} tokens, breaks at "
                   f"{first_invalid_length}, no position variant "
                   "rescues full length")
        mechanism = ("inserted-cache length / attention load, "
                     "not splice position")
        remedy = ("cap inserted cache per summarizer near the "
                  "last valid length, compress agent caches, or "
                  "hierarchical summarizers")
    return {
        "verdict": verdict,
        "floor_valid": bool(floor_valid),
        "floor_valid_count": floor.get("candidates_valid"),
        "floor_candidates_total": floor.get("candidates_total"),
        "valid_by_cache_length": {
            str(n): lengths[n].get("candidates_valid")
            for n in ordered},
        "last_valid_cache_length": last_valid_length,
        "first_invalid_cache_length": first_invalid_length,
        "valid_by_insertion_variant": {
            name: pt.get("candidates_valid")
            for name, pt in variants.items()},
        "rescuing_variants": rescuers,
        "mechanism": mechanism,
        "remedy": remedy,
        "task_contract": TASK_CONTRACT,
        "caveat": ("8 candidates/point, temperature 0.8, one "
                   "prompt-only agent sliced from its first "
                   "token, easy grid-points task; lengths "
                   "measured, not universal"),
    }


def novelty_metrics(agents, agent_focus, focuses) -> dict:
    """Recorded as data only in v10; novelty is not a gate."""
    out = {}
    for label, vectors in (
        ("mean_hidden", [a.mean_hidden for a in agents]),
        ("last_hidden", [a.last_hidden for a in agents]),
    ):
        within, between = [], []
        for i, j in itertools.combinations(range(len(agents)), 2):
            d = cosine_distance(vectors[i], vectors[j])
            (within if agent_focus[i] == agent_focus[j] else between).append(d)
        kept = select_novel(vectors, keep=min(8, len(agents)))
        out[label] = {
            "within_focus_distance_mean": float(np.mean(within)),
            "between_focus_distance_mean": float(np.mean(between)),
            "separates": bool(np.mean(between) > np.mean(within)),
            "kept_indices": kept,
            "kept_focuses": sorted({agent_focus[i] for i in kept}),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="pilot_phase0_results.json")
    parser.add_argument("--agents-per-focus", type=int, default=4)
    parser.add_argument("--latent-steps", type=int, default=40)
    args = parser.parse_args()

    import torch

    from avenia_swarm.engine import LatentEngine

    results: dict = {"version": "v24-cache-insertion-dissection",
                     "gates": {}, "measurements": {}}
    if not torch.cuda.is_available():
        results["gates"]["gpu"] = {"pass": False, "reason": "no CUDA device"}
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))
        return 1
    results["measurements"]["gpu"] = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()

    config = SwarmConfig()
    started = time.perf_counter()
    engine = LatentEngine.load(config)
    results["measurements"]["model_load_seconds"] = time.perf_counter() - started
    results["measurements"]["gamma"] = engine._gamma
    results["measurements"]["rope_audit"] = engine.rope_audit()

    # Latent loop sanity on a small agent set; novelty metrics recorded
    # alongside as data, not a gate.
    focuses = focuses_for(SwarmType.REFINEMENT)[:3]
    agents, agent_focus, agent_texts = [], [], []
    for focus in focuses:
        for prompt in agent_prompts(SwarmType.REFINEMENT, focus, args.agents_per_focus):
            text = f"{PROBLEM}\n\n{PARENT}\n{prompt.render()}\nThink about how to improve it."
            agents.append(engine.run_agent(text, latent_steps=args.latent_steps))
            agent_focus.append(focus)
            agent_texts.append(text)

    all_norms = [n for a in agents for n in a.hidden_norms]
    results["gates"]["latent_loop"] = {
        "pass": bool(all(np.isfinite(all_norms)) and max(all_norms) < 1e4),
        "agents": len(agents),
        "latent_steps": args.latent_steps,
        "norm_min": min(all_norms),
        "norm_max": max(all_norms),
        "norm_mean": float(np.mean(all_norms)),
        "agent_seconds_mean": float(np.mean([a.seconds for a in agents])),
    }
    results["measurements"]["novelty"] = novelty_metrics(
        agents, agent_focus, focuses
    )

    # Summarizer sanity: no agent cache, code-fence prefill so the
    # model must continue a function body instead of discussing the
    # plan. The gate judges the continuation, not the prefilled
    # signature.
    sanity_tail = (
        f"{PARENT}\nThink briefly (at most about 150 words), "
        "then write an improved complete program. "
        "Keep the program short: at most 30 lines, no "
        "docstring, no comments, and close the fence "
        "immediately after the function."
    )

    def run_sampled_point(subset, insertion="mid"):
        """8 sampled candidates, v19 no-think base: empty-think
        prefill, indented code prefill, 256-token budget,
        first-block extraction. Evaluator picks the best.
        ``insertion`` is the engine splice mode (v24 dissection)."""
        candidates = []
        cache_tokens = None
        total_seconds = 0.0
        for seed in SAMPLE_SEEDS:
            out = engine.run_summarizer(
                PROBLEM, subset, sanity_tail, SwarmType.REFINEMENT,
                max_new_tokens=SOLVE_MAX_NEW_TOKENS, seed=seed,
                temperature=SAMPLE_TEMPERATURE,
                no_think=True,
                assistant_prefill=CODE_PREFILL,
                insertion=insertion,
            )
            block = extract_code_block(CODE_PREFILL, out.text,
                                       out.new_tokens)
            program = block["program"]
            cache_tokens = out.cache_tokens
            total_seconds += out.seconds
            candidates.append({
                "seed": seed,
                "temperature": SAMPLE_TEMPERATURE,
                "new_tokens": out.new_tokens,
                "token_budget": SOLVE_MAX_NEW_TOKENS,
                "stopped_by": block["stopped_by"],
                "fence_emitted": block["fence_emitted"],
                "seconds": out.seconds,
                "quality": code_continuation_quality(program),
                "program": program,
                "program_head": program[:2000],
                "evaluator": evaluate_points(program),
            })
        summary = summarize_candidates(candidates)
        summary.update({
            "agents": len(subset),
            "total_agent_cache_tokens": int(sum(
                a.cache[0][0].shape[2] for a in subset)),
            "total_latent_positions": int(sum(
                a.cache[0][0].shape[2] - a.prompt_tokens
                for a in subset)),
            "summarizer_cache_tokens": cache_tokens,
            "seconds_total": total_seconds,
            "sampling": {"candidates": SAMPLE_CANDIDATES,
                         "temperature": SAMPLE_TEMPERATURE,
                         "seeds": list(SAMPLE_SEEDS)},
            "generation": "no_think_v19_base",
            "insertion": insertion,
            "failing_stages": [
                c["evaluator"].get("stage") for c in candidates
                if not c["evaluator"].get("valid")],
        })
        return summary

    # Floor: no agent cache, sampled the same way as every point.
    floor = run_sampled_point([])
    results["gates"]["summarizer_sanity"] = {
        "pass": bool(floor["candidates_valid"] > 0),
        "prefill": CODE_PREFILL,
        "thinking_allowed": "no_think_v19_base",
        **floor,
    }

    # v24 insertion dissection: one prompt-only agent cache,
    # sliced to graded lengths (mid insertion), plus position
    # variants at full length. The agent is agents[0] with its
    # latent segment cut away, so no latent positions are present
    # in any dissection point.
    dissection_agent = slice_agent_cache(agents[0], agents[0].prompt_tokens)
    full_length = int(agents[0].prompt_tokens)
    length_points = {}
    for keep in CACHE_LENGTHS:
        if keep < full_length:
            point = run_sampled_point(
                [slice_agent_cache(dissection_agent, keep)])
            point["cache_length"] = keep
            length_points[keep] = point
    full_mid = run_sampled_point([dissection_agent])
    full_mid["cache_length"] = full_length
    length_points[full_length] = full_mid
    variants = {"mid": full_mid}
    for mode in ("prefix", "mid_no_relocate"):
        point = run_sampled_point([dissection_agent], insertion=mode)
        point["cache_length"] = full_length
        variants[mode] = point

    naive_source = extract_program(
        "```python\n", PARENT.split("```python\n", 1)[1])
    interpretation = interpret_insertion_dissection(
        floor, length_points, variants)
    all_points = list(length_points.values()) + [
        variants[m] for m in ("prefix", "mid_no_relocate")]
    results["gates"]["insertion_dissection"] = {
        "pass": bool(
            floor["candidates_total"] == SAMPLE_CANDIDATES
            and all(pt["candidates_total"] == SAMPLE_CANDIDATES
                    for pt in all_points)
        ),
        "agent_focus": str(agent_focus[0]),
        "full_cache_length": full_length,
        "slice": "first N tokens of one prompt-only agent cache",
        "floor_no_cache": floor,
        "length_points": {f"cache_{n}": length_points[n]
                          for n in sorted(length_points)},
        "insertion_variants": variants,
        "baseline_naive_evaluator": evaluate_points(naive_source),
        "task_contract": TASK_CONTRACT,
        "interpretation": interpretation,
    }

    # Measured budget.
    results["measurements"]["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    results["gates"]["budget_measured"] = {
        "pass": bool(results["measurements"]["peak_vram_gb"] < 15.5),
        "peak_vram_gb": results["measurements"]["peak_vram_gb"],
    }

    results["all_gates_pass"] = all(g["pass"] for g in results["gates"].values())
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return 0 if results["all_gates_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
