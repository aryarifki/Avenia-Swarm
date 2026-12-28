"""Phase 0 pilot v10: KV-transfer diagnostic matrix on one Kaggle T4.

Run as a Kaggle batch kernel (GPU, internet on for the model download)
or directly:

    python kaggle/pilot_phase0.py --out pilot_phase0_results.json

History: v8 proved the latent loop and budget but the summarizer
degenerated in both cache conditions (raw prompts). v9 added the chat
template; degeneration vanished, but the reasoning model spent the
whole sanity budget inside <think>, novelty separation flipped, and
the KV probe still degenerated with an agent cache inserted while
thinking normally without one.

v10 is a diagnostic matrix, not a full pilot rerun. It isolates where
the cache insertion breaks:

- summarizer sanity with a prefilled empty think block (no-think) and
  a larger token budget;
- one planted-fact probe, greedy and short, in four conditions:
  prompt-only agent cache (no latent steps), full latent agent cache,
  wrong-secret agent cache, and no cache at all;
- novelty recorded with two metrics (mean hidden, last-step hidden)
  as data only, not a gate;
- latent loop and budget measured briefly on a small agent set.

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
    """The four probe conditions. Only the agent cache differs; the
    question, fact, decoding, and framing are identical."""
    return [
        {"name": "prompt_only_cache", "fact": SECRET, "latent_steps": 0},
        {"name": "latent_full_cache", "fact": SECRET,
         "latent_steps": latent_steps},
        {"name": "wrong_secret_cache", "fact": WRONG_SECRET,
         "latent_steps": latent_steps},
        {"name": "no_cache", "fact": None, "latent_steps": None},
    ]


def interpret_matrix(found: dict[str, bool]) -> str:
    """Read the diagnostic matrix. ``found`` maps variant name to
    whether the true SECRET appeared in that variant's output."""
    if found.get("wrong_secret_cache") or found.get("no_cache"):
        return (
            "probe_leaks: the true fact appeared without a cache that "
            "contains it, so recall in the other variants proves nothing"
        )
    prompt_only = bool(found.get("prompt_only_cache"))
    latent_full = bool(found.get("latent_full_cache"))
    if prompt_only and latent_full:
        return (
            "transfer_works: prompt-only and latent caches both carry "
            "the fact; the v9 failure was framing/think budget"
        )
    if prompt_only and not latent_full:
        return (
            "latent_positions_break_it: prompt cache transfers, latent "
            "cache does not; damage is in the latent positions/cache"
        )
    if latent_full and not prompt_only:
        return (
            "latent_only: latent cache transfers but prompt-only does "
            "not; inspect prompt-cache framing before concluding"
        )
    return (
        "insertion_breaks_it: neither cache transfers; damage is in "
        "cache insertion, RoPE relocation, or summarizer framing"
    )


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
    parser.add_argument("--agents-per-focus", type=int, default=2)
    parser.add_argument("--latent-steps", type=int, default=40)
    args = parser.parse_args()

    import torch

    from avenia_swarm.engine import LatentEngine

    results: dict = {"version": "v10-diagnostic-matrix",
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

    # Summarizer sanity: no agent cache, empty-think prefill so the
    # reasoning model answers instead of thinking past the budget.
    sanity_tail = (
        f"{PARENT}\nWrite an improved complete program. "
        "Reply with only the code in one python block."
    )
    sanity = engine.run_summarizer(
        PROBLEM, [], sanity_tail, SwarmType.REFINEMENT,
        max_new_tokens=512, seed=0, no_think=True,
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

    # KV diagnostic matrix: identical question and greedy decoding,
    # only the inserted agent cache differs.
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
        probe = engine.run_summarizer(
            PROBLEM,
            [agent] if agent is not None else [],
            PROBE_TAIL,
            SwarmType.REFINEMENT,
            max_new_tokens=16,
            seed=0,
            temperature=0.0,
            no_think=True,
        )
        variants[spec["name"]] = {
            "fact": spec["fact"],
            "latent_steps": spec["latent_steps"],
            "agent_cache_tokens": agent_cache_tokens,
            "summarizer_cache_tokens": probe.cache_tokens,
            "secret_in_output": SECRET in probe.text,
            "wrong_secret_in_output": WRONG_SECRET in probe.text,
            "text": probe.text[:200],
            "seconds": probe.seconds,
        }
    found = {name: v["secret_in_output"] for name, v in variants.items()}
    controls_clean = not found["wrong_secret_cache"] and not found["no_cache"]
    results["gates"]["kv_matrix"] = {
        "pass": bool(
            controls_clean
            and (found["prompt_only_cache"] or found["latent_full_cache"])
        ),
        "variants": variants,
        "controls_clean": controls_clean,
        "interpretation": interpret_matrix(found),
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
