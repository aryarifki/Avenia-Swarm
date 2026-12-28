"""Phase 0 pilot v13: production latent path on one Kaggle T4.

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

v13 is the bridge to the production path:

- engine relocation uses the model inv_freq buffer by default and
  fails loudly if it is unavailable (no config-theta fallback);
- one full latent agent (prompt + 40 latent steps) carrying the
  planted fact, spliced mid-turn with the new default relocation,
  forced-answer probe, plus no-cache and plain-positive controls;
- all focus agents (12 = 3 focuses x 4) run latent, their caches
  concatenated into one summarizer that writes solve(n) from a
  code-fence prefill; gate judges code continuation, and a small
  circle-packing evaluator scores the result as data, not a gate;
- sanity, latent loop, budget as before; novelty data only.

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


def probe_variants(latent_steps: int) -> list[dict]:
    """v13 production probe: one full latent agent carrying the
    fact, spliced mid-turn with the engine's default relocation
    (model inv_freq since v13), plus the two controls that prove
    the probe itself is honest."""
    return [
        {"name": "latent_full", "fact": SECRET,
         "latent_steps": latent_steps, "insertion": "mid"},
        {"name": "no_cache", "fact": None, "latent_steps": None,
         "insertion": "mid"},
        {"name": "positive_plain", "fact": None, "latent_steps": None,
         "insertion": "mid", "fact_in_prompt": True},
    ]


def interpret_probe(found: dict[str, bool]) -> str:
    if found.get("no_cache"):
        return ("probe_leaks: the true fact appeared with no cache, "
                "so recall elsewhere proves nothing")
    if not found.get("positive_plain"):
        return ("prefill_or_model: fact in the summarizer prompt did "
                "not surface; cache condition proves nothing")
    if found.get("latent_full"):
        return ("production_path_transfers: full latent cache with "
                "default inv_freq relocation recalled the fact")
    return ("latent_cache_still_unreadable: prompt-only cache "
            "transferred in v12 but the full latent cache does not; "
            "latent positions are the remaining suspect")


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

    results: dict = {"version": "v13-production-latent",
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

    # Production KV probe: identical question, forced answer prefill,
    # and greedy decoding; only where the fact lives differs.
    variants = {}
    for spec in probe_variants(args.latent_steps):
        agent = None
        agent_cache_tokens = 0
        if spec["fact"] is not None:
            agent = engine.run_agent(
                secret_prompt(spec["fact"]),
                latent_steps=spec["latent_steps"],
            )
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
            "latent_steps": spec["latent_steps"],
            "agent_cache_tokens": agent_cache_tokens,
            "summarizer_cache_tokens": probe.cache_tokens,
            "secret_in_output": SECRET in probe.text,
            "wrong_secret_in_output": WRONG_SECRET in probe.text,
            "text": probe.text[:200],
            "seconds": probe.seconds,
        }
    found = {name: v["secret_in_output"] for name, v in variants.items()}
    controls_clean = not found["no_cache"]
    results["gates"]["kv_latent_production"] = {
        "pass": bool(
            controls_clean
            and found["positive_plain"]
            and found["latent_full"]
        ),
        "answer_prefill": ANSWER_PREFILL,
        "variants": variants,
        "controls_clean": controls_clean,
        "interpretation": interpret_probe(found),
    }

    # Multi-agent production path: every focus agent's latent cache
    # concatenated into one summarizer with default inv_freq
    # relocation, writing solve(n) from the code-fence prefill.
    multi_tail = (
        f"{PARENT}\nWrite an improved complete program. "
        "Reply with only the code in one python block."
    )
    multi_started = time.perf_counter()
    multi = engine.run_summarizer(
        PROBLEM, agents, multi_tail, SwarmType.REFINEMENT,
        max_new_tokens=512, seed=0, no_think=True,
        assistant_prefill=CODE_PREFILL,
    )
    multi_quality = code_continuation_quality(multi.text)
    program = extract_program(CODE_PREFILL, multi.text)
    results["gates"]["multi_agent_summarizer"] = {
        **multi_quality,
        "agents": len(agents),
        "agent_cache_tokens_total": int(
            sum(a.cache[0][0].shape[2] for a in agents)),
        "summarizer_cache_tokens": multi.cache_tokens,
        "new_tokens": multi.new_tokens,
        "seconds": multi.seconds,
        "wall_seconds": time.perf_counter() - multi_started,
        "output_head": multi.text[:500],
        "program": program[:4000],
        "evaluator": evaluate_packing(program),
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
