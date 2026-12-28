"""Phase 0 pilot v12: cache-insertion dissection on one Kaggle T4.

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

v11 forces the answer opening so generated tokens carry the measured
content directly:

- summarizer sanity prefilled with a code fence and ``def solve(n):``;
  the gate judges the code continuation (return, indented body,
  unique-line ratio), not the prefilled signature;
- one planted-fact probe, greedy, assistant turn prefilled with
  "The calibration constant is" after an empty think block, only 8
  tokens generated, in five conditions: prompt-only agent cache,
  full latent agent cache, wrong-secret agent cache, no cache, and a
  plain positive control with the fact written in the summarizer's
  own prompt (if that fails, the prefill/model is at fault, not the
  cache);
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
    """v12 insertion dissection. Prompt-only agent cache in every
    cache condition so latent positions cannot confound; only the
    insertion mechanics differ. Tail position_ids already continue
    after head + inserted cache in the v11 code (audited), so the
    fourth cache condition instead relocates with the model's own
    inv_freq buffer: v11 relocation read rope_theta from config
    with a silent 10000.0 default, never verified."""
    base = {"fact": SECRET, "latent_steps": 0}
    return [
        {"name": "baseline_mid", **base, "insertion": "mid"},
        {"name": "mid_no_relocate", **base,
         "insertion": "mid_no_relocate"},
        {"name": "prefix", **base, "insertion": "prefix"},
        {"name": "mid_model_inv_freq", **base,
         "insertion": "mid_model_inv_freq"},
        {"name": "no_cache", "fact": None, "latent_steps": None,
         "insertion": "mid"},
        {"name": "positive_plain", "fact": None, "latent_steps": None,
         "insertion": "mid", "fact_in_prompt": True},
    ]


CACHE_CONDITIONS = ("baseline_mid", "mid_no_relocate", "prefix",
                    "mid_model_inv_freq")

CAUSE = {
    "baseline_mid": "baseline transfers this run; v11 failure was "
                    "not insertion mechanics",
    "mid_no_relocate": "relocation itself breaks it: unrelocated "
                       "keys transfer, rotated keys do not",
    "prefix": "mid-turn splice breaks it: cache as prefix "
              "transfers, spliced inside the user turn does not",
    "mid_model_inv_freq": "config rope_theta was wrong: rotating "
                          "with the model inv_freq transfers",
}


def interpret_matrix(found: dict[str, bool]) -> str:
    if found.get("no_cache"):
        return ("probe_leaks: the true fact appeared with no cache, "
                "so recall elsewhere proves nothing")
    if not found.get("positive_plain"):
        return ("prefill_or_model: fact in the summarizer prompt did "
                "not surface; cache conditions prove nothing")
    hits = [n for n in CACHE_CONDITIONS if found.get(n)]
    if not hits:
        return ("insertion_still_breaks_it: no insertion variant "
                "transfers; dissect relocation formula / cache "
                "representation line by line")
    return "first_hit=" + hits[0] + ": " + CAUSE[hits[0]] + (
        "; also hits: " + ", ".join(hits[1:]) if len(hits) > 1 else "")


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

    results: dict = {"version": "v12-insertion-dissection",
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
    sanity_lines = [ln.strip() for ln in sanity.text.splitlines() if ln.strip()]
    unique_ratio = (
        len(set(sanity_lines)) / len(sanity_lines) if sanity_lines else 0.0
    )
    has_return = "return" in sanity.text
    has_indented_body = any(
        ln[:1] in (" ", "\t") and ln.strip()
        for ln in sanity.text.splitlines()
    )
    results["gates"]["summarizer_sanity"] = {
        "pass": bool(has_return and has_indented_body and unique_ratio > 0.5),
        "prefill": CODE_PREFILL,
        "has_return": has_return,
        "has_indented_body": has_indented_body,
        "unique_line_ratio": unique_ratio,
        "new_tokens": sanity.new_tokens,
        "output_head": sanity.text[:500],
    }

    # KV diagnostic matrix: identical question, forced answer prefill,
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
    results["gates"]["kv_matrix"] = {
        "pass": bool(
            controls_clean
            and found["positive_plain"]
            and any(found[n] for n in CACHE_CONDITIONS)
        ),
        "answer_prefill": ANSWER_PREFILL,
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
