"""Phase 0 pilot v14: latent-step damage curve on one Kaggle T4.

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

v14 measures the damage curve per latent step:

- one fact agent runs 40 latent steps; its cache is sliced to
  prompt + 0/1/5/10/20/40 latent positions from the same trajectory
  (step 0 from a separate prompt-only run), each slice spliced
  mid-turn with default inv_freq relocation, forced-answer probe;
- prompt-only-after-latent: the full agent's cache cut back to the
  prompt segment, proving whether running latent damages the prompt
  segment or only the latent positions pollute attention;
- no-cache and plain-positive controls as in v13;
- per-segment key/value norm statistics (prompt vs latent) as
  explanatory data for the curve;
- sanity, latent loop, budget as before; novelty data only; the
  multi-agent concatenation is not repeated until the curve is known.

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
    "Write a Python function solve(n) that returns a packing of n equal "
    "circles in a unit square maximizing the sum of radii. The evaluator "
    "checks that circles lie inside the square and do not overlap, and "
    "scores the sum of radii."
)
PARENT = (
    "Current best program:\n```python\n"
    "def solve(n):\n    return [(0.5, 0.5, 0.5)] * n\n```\n"
    "Evaluator feedback: score 0.5, circles overlap for n > 1.\n"
)
SECRET = "7319"
WRONG_SECRET = "4820"
PROBE_TAIL = (
    "Question: what is the calibration constant for this problem "
    "instance? Answer with only the number, nothing else."
)
ANSWER_PREFILL = "The calibration constant is"
CODE_PREFILL = "```python\ndef solve(n):"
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


CURVE_STEPS = (0, 1, 5, 10, 20, 40)


def probe_variants(latent_steps: int = 40) -> list[dict]:
    """v14 damage curve: the fact agent's cache sliced to prompt +
    N latent positions for N in CURVE_STEPS (capped at latent_steps),
    the prompt-only-after-latent cut, plus the two controls.

    ``slice_steps`` is how many latent positions of the full agent's
    cache are kept; step 0 runs a separate prompt-only agent so the
    prompt-only-after-latent cut can prove the prompt segment itself
    survived the latent run."""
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


def extract_program(prefill: str, continuation: str) -> str:
    """Program text from the code-fence prefill plus continuation,
    cut at the closing fence if the model emitted one."""
    text = prefill + continuation
    if text.startswith("```python"):
        text = text[len("```python"):]
    fence = text.find("```")
    if fence != -1:
        text = text[:fence]
    return text.strip() + "\n"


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

    results: dict = {"version": "v14-latent-curve",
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
    agents, agent_focus = [], []
    for focus in focuses:
        for prompt in agent_prompts(SwarmType.REFINEMENT, focus, args.agents_per_focus):
            text = f"{PROBLEM}\n\n{PARENT}\n{prompt.render()}\nThink about how to improve it."
            agents.append(engine.run_agent(text, latent_steps=args.latent_steps))
            agent_focus.append(focus)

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
        f"{PARENT}\nWrite an improved complete program. "
        "Reply with only the code in one python block."
    )
    sanity = engine.run_summarizer(
        PROBLEM, [], sanity_tail, SwarmType.REFINEMENT,
        max_new_tokens=384, seed=0, no_think=True,
        assistant_prefill=CODE_PREFILL,
    )
    sanity_quality = code_continuation_quality(sanity.text)
    results["gates"]["summarizer_sanity"] = {
        **sanity_quality,
        "prefill": CODE_PREFILL,
        "new_tokens": sanity.new_tokens,
        "output_head": sanity.text[:500],
    }

    # Latent-step damage curve: one fact agent runs the full latent
    # trajectory; each condition slices its cache to prompt + N
    # latent positions from that same trajectory. Step 0 is a
    # separate prompt-only run; prompt_only_after_latent cuts the
    # full agent's cache back to the prompt segment.
    full_agent = engine.run_agent(
        secret_prompt(SECRET), latent_steps=args.latent_steps)
    prompt_agent = engine.run_agent(
        secret_prompt(SECRET), latent_steps=0)
    segment_norms = cache_segment_norms(full_agent)
    variants = {}
    for spec in probe_variants(args.latent_steps):
        agent = None
        agent_cache_tokens = 0
        if spec["fact"] is not None:
            if spec["name"] == "steps_0":
                agent = prompt_agent
            else:
                keep = full_agent.prompt_tokens + spec["slice_steps"]
                agent = slice_agent_cache(full_agent, keep)
            agent_cache_tokens = int(agent.cache[0][0].shape[2])
        tail = POSITIVE_TAIL if spec.get("fact_in_prompt") else PROBE_TAIL
        probe = engine.run_summarizer(
            PROBLEM,
            [agent] if agent is not None else [],
            tail,
            SwarmType.REFINEMENT,
            max_new_tokens=8,
            seed=0,
            temperature=0.0,
            no_think=True,
            assistant_prefill=ANSWER_PREFILL,
            insertion=spec["insertion"],
        )
        variants[spec["name"]] = {
            "fact": spec["fact"],
            "fact_in_prompt": bool(spec.get("fact_in_prompt")),
            "insertion": spec["insertion"],
            "slice_steps": spec["slice_steps"],
            "after_latent": bool(spec.get("after_latent")),
            "agent_cache_tokens": agent_cache_tokens,
            "summarizer_cache_tokens": probe.cache_tokens,
            "secret_in_output": SECRET in probe.text,
            "wrong_secret_in_output": WRONG_SECRET in probe.text,
            "text": probe.text[:200],
            "seconds": probe.seconds,
        }
    found = {name: v["secret_in_output"] for name, v in variants.items()}
    controls_clean = not found["no_cache"]
    interpretation = interpret_curve(found)
    results["gates"]["kv_latent_curve"] = {
        # The curve is diagnostic: the gate proves the probe itself
        # is honest (controls clean, positive surfaces, prompt-only
        # cache transfers as in v12). Where the fact vanishes along
        # the curve is the measurement, recorded in interpretation.
        "pass": bool(
            controls_clean
            and found["positive_plain"]
            and found["steps_0"]
            and found["prompt_only_after_latent"]
        ),
        "answer_prefill": ANSWER_PREFILL,
        "variants": variants,
        "controls_clean": controls_clean,
        "cache_segment_norms": segment_norms,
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
