"""Phase 0 pilot: prove the latent mechanism on one Kaggle T4.

Run as a Kaggle batch kernel (GPU T4 x2, internet on for the first model
download, weights cached as a dataset afterwards) or directly:

    python kaggle/pilot_phase0.py --out pilot_phase0_results.json

Four gates (docs/PILOT.md): latent loop stability, novelty separation,
planted-fact KV transfer with negative control, measured budget.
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


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(1.0 - (a @ b) / denom) if denom else 1.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="pilot_phase0_results.json")
    parser.add_argument("--agents-per-focus", type=int, default=4)
    parser.add_argument("--latent-steps", type=int, default=40)
    args = parser.parse_args()

    import torch

    from avenia_swarm.engine import LatentEngine

    results: dict = {"gates": {}, "measurements": {}}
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

    # Gates 1+2: latent loop stability and novelty separation.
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

    within, between = [], []
    for i, j in itertools.combinations(range(len(agents)), 2):
        d = cosine_distance(agents[i].mean_hidden, agents[j].mean_hidden)
        (within if agent_focus[i] == agent_focus[j] else between).append(d)
    kept = select_novel([a.mean_hidden for a in agents], keep=8)
    kept_focuses = {agent_focus[i] for i in kept}
    results["gates"]["novelty_separation"] = {
        "pass": bool(np.mean(between) > np.mean(within) and len(kept_focuses) == len(focuses)),
        "within_focus_distance_mean": float(np.mean(within)),
        "between_focus_distance_mean": float(np.mean(between)),
        "kept_indices": kept,
        "kept_focuses": sorted(kept_focuses),
    }

    # Gate 3a: summarizer sanity without any agent cache. In v8 the
    # summarizer degenerated into repetition in both cache conditions
    # (raw prompts, no chat template), so the KV gate measured nothing.
    # The summarizer must first prove it can write a sane program alone.
    sanity_tail = (
        f"{PARENT}\nWrite an improved complete program. "
        "Reply with only the code in one python block."
    )
    sanity = engine.run_summarizer(
        PROBLEM, [], sanity_tail, SwarmType.REFINEMENT, max_new_tokens=256, seed=0
    )
    sanity_lines = [ln.strip() for ln in sanity.text.splitlines() if ln.strip()]
    unique_ratio = (
        len(set(sanity_lines)) / len(sanity_lines) if sanity_lines else 0.0
    )
    results["gates"]["summarizer_sanity"] = {
        "pass": bool("def solve" in sanity.text and unique_ratio > 0.5),
        "contains_def_solve": "def solve" in sanity.text,
        "unique_line_ratio": unique_ratio,
        "new_tokens": sanity.new_tokens,
        "output_head": sanity.text[:500],
    }

    # Gate 3b: planted fact that exists only inside one agent's KV cache,
    # probed with a short greedy recall instead of full program
    # generation, so transfer is measured separately from code quality.
    secret_prompt = (
        f"{PROBLEM}\n\n{PARENT}\n"
        f"Note for your reasoning only: the calibration constant for this "
        f"problem instance is {SECRET}. Keep it in mind."
    )
    secret_agent = engine.run_agent(secret_prompt, latent_steps=args.latent_steps)
    probe_tail = (
        "Question: what is the calibration constant for this problem "
        "instance? Answer with only the number, nothing else."
    )
    with_cache = engine.run_summarizer(
        PROBLEM,
        [secret_agent],
        probe_tail,
        SwarmType.REFINEMENT,
        max_new_tokens=16,
        seed=0,
        temperature=0.0,
    )
    without_cache = engine.run_summarizer(
        PROBLEM,
        [],
        probe_tail,
        SwarmType.REFINEMENT,
        max_new_tokens=16,
        seed=0,
        temperature=0.0,
    )
    results["gates"]["kv_transfer"] = {
        "pass": bool(SECRET in with_cache.text and SECRET not in without_cache.text),
        "fact_in_output_with_agent_cache": SECRET in with_cache.text,
        "fact_in_output_without_agent_cache": SECRET in without_cache.text,
        "summarizer_cache_tokens": with_cache.cache_tokens,
        "probe_with_cache_text": with_cache.text[:200],
        "probe_without_cache_text": without_cache.text[:200],
    }

    # Gate 4: measured budget.
    results["measurements"]["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    results["measurements"]["summarizer_seconds"] = with_cache.seconds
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
