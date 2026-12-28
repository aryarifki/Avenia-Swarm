![Avenia Swarm banner: the one-eyed Avenia mark surrounded by a swarm of latent agent nodes, latent agents on VibeThinker-3B](assets/avenia-swarm-banner.svg)

# Avenia Swarm

Latent agent swarms for evolutionary discovery and optimization, built on the
architecture of **SwarmEvolve** (Jiang & Karniadakis, arXiv:2611.08483):
hundreds of low-cost agents reason in latent space without decoding text,
communicate by passing KV caches, and a summarizer agent crosses their ideas
over into one new candidate program per swarm. A deterministic evaluator
scores every candidate, and the archive of scored candidates feeds the next
round.

This project adapts that architecture to hardware and models we actually
have, with one explicit goal: **match or exceed the paper's capability, not
merely reproduce it at a smaller scale.**

## Why this design

- **Model: WeiboAI/VibeThinker-3B.** Same architecture as Qwen2.5-Coder-3B
  (36 layers, 2 KV heads), so its KV cache costs only ~36 KB per token, a
  quarter of Qwen3-4B. That makes the paper's full swarm scale
  (10 swarms x 45 agents, novelty filter keeping 30) fit on a single
  16 GB GPU. Its post-training targets verifiable mathematical and coding
  reasoning, the exact domain evolutionary program search lives on.
  Benchmark figures are the authors' own and use multi-sample protocols;
  this repo treats them as a hypothesis to test, not a fact to cite.
- **GPU backend: Kaggle T4 x2 today, replaceable tomorrow.** The latent
  engine needs a GPU; the coordinator, archive, and evaluator do not.
  Kaggle is the current GPU source (~30 GPU-hours/week, 12 h sessions),
  not a permanent dependency.
- **Swarm only where it earns its keep.** A latent swarm run is a batch
  search job for problems with a scorer: program search, constructions,
  parameter optimization. Ordinary parallel work stays with ordinary
  subagents. Reading past swarm results never needs a GPU.

## Architecture in one round

1. **Form swarms.** 10 swarms of 45 latent agents: 4 refinement (best
   archive programs), 3 hybridization (mix of top programs), 2 exploration
   (whole archive plus parentless agents), 1 fresh-start (initial program).
   Every agent gets a unique combination of swarm focus, phrasing, and way
   of thinking.
2. **Reason in latent space.** Each agent reads the problem, its focus, and
   one parent program with its evaluation feedback, then takes 40 latent
   reasoning steps. No text is decoded.
3. **Filter for novelty.** Each agent is represented by its mean hidden
   state; greedy farthest-point selection in cosine distance keeps the
   30 most distinct agents per swarm.
4. **Cross over in latent space.** The summarizer reads the concatenated
   KV caches of the kept agents (keys rotated to their new positions),
   plus the problem and parent programs, and writes one new program.
5. **Tune parameters.** A separate agent proposes up to 8 one-number edits
   to the best program per round.
6. **Evaluate and archive.** Duplicates are discarded, syntax is checked,
   the deterministic evaluator scores each program, and scored programs
   enter the archive with their logs for the next round.

Improvements over the paper are planned in layers, each behind a measured
gate: MAP-Elites-style archive niches, adaptive swarm allocation,
evaluator-driven repair, and final-candidate claim verification. See
[docs/DESIGN.md](docs/DESIGN.md).

## Status

Pilot stage. The repository contains the design, the configuration and
archive core, the novelty filter, the latent engine
(`src/avenia_swarm/engine.py`, with its pure-math core unit-tested in
`latent_math.py`), and the Phase 0 pilot kernel
(`kaggle/pilot_phase0.py`) implementing the four mechanism gates in
[docs/PILOT.md](docs/PILOT.md). No scale-up claim is made before those
gates pass on a real T4 with recorded measurements.

## Layout

```text
docs/DESIGN.md        architecture, decisions, hardware and model analysis
docs/PILOT.md         mechanism pilot protocol and success gates
src/avenia_swarm/     engine package (config, archive, novelty, focuses)
tests/                unit tests for the core logic
kaggle/               Kaggle kernel plan and requirements
examples/             evaluator/problem examples (added with the pilot)
```

## Relationship to Avenia Stack

This repository is the source of truth for the swarm engine. Once proven,
Avenia Stack integrates the *caller* layer only: a skill for OpenCode/agy,
a pinned engine version, and the launch path that submits a run to the GPU
backend and reads back the scored archive. The latent engine itself never
runs inside the phone container.

## License

Apache-2.0, see [LICENSE](LICENSE). SwarmEvolve is cited as the
architectural basis; this is an independent implementation.
