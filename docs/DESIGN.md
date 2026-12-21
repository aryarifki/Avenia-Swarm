# Avenia Swarm — Design

Date: 2026-12-21. Status: foundation, pre-pilot. Every capability claim in
this document is either cited to its source or marked as a hypothesis with
the gate that will test it.

## 1. Basis: SwarmEvolve

SwarmEvolve (Jiang & Karniadakis, arXiv:2611.08483v1, 5 Nov 2026) is an
evolutionary program-search framework in which swarms of latent agents
reason without decoding text and communicate by passing KV caches.

Mechanism, as published:

- Latent reasoning: the last hidden state `h_t` is mapped back to an input
  embedding `e_{t+1} = gamma * Wa h_t / ||Wa h_t||`, where `Wa` is the
  ridge-regression alignment from output to input embedding space and
  `gamma` is the mean input-embedding norm. Each latent step appends one
  position to the KV cache. No tokens are sampled.
- Latent communication: a summarizer's KV cache is the concatenation of
  its agents' caches plus its own prompt. Because positions use RoPE,
  each cached key block moved to offset `delta` must be rotated by
  `R_delta`; values carry no position and are concatenated unchanged.
- One round: 10 swarms x 45 agents (4 refinement, 3 hybridization,
  2 exploration, 1 fresh-start). Each agent reads the problem, a focus
  prompt (14 aspects or 14 perspectives, 5 phrasings, 9 ways of thinking,
  combined uniquely), and one parent program with evaluation feedback,
  then takes 40 latent steps. All 450 agents run as one batch; agents
  reading the same program share its KV cache via paged attention.
- Novelty filter: agent = mean hidden state over its 40 steps, centered
  on the swarm mean and normalized; greedy farthest-point selection in
  cosine distance, seeded with the agent closest to the mean, keeps 30
  of 45.
- Summarizer temperatures by swarm type: refinement 0.3, hybridization
  0.5, exploration and fresh-start 0.8 (top-p 0.95, top-k 20, max 4096
  new tokens). A parameter-tuning agent (temperature 1.0, max 24 tokens)
  proposes up to 8 one-number edits to the best program per round.
- Evaluation: duplicates discarded, syntax checked, missing standard
  imports added, deterministic evaluator scores on CPU; scored programs
  enter the archive with scores, logs, and errors.

Published results (Qwen3 8B/14B/32B-FP8, 60 min, one GPU, 21 problems,
3 seeds): highest average score at every model size (0.804 / 0.837 /
0.869); 734 programs/hour vs 158 / 99 / 81 for OpenEvolve, ShinkaEvolve,
CodeEvolve; baselines' 60-minute scores reached in a median of 3-8
minutes; three problems improved beyond AlphaEvolve's published
constructions using a frozen Qwen3 8B.

Ablations that drive our decisions:

- Replacing latent reasoning with text reasoning hurts: 40 text tokens
  score 0.796 and 256 tokens 0.767 vs 0.804 latent, at 663 and 402
  programs/hour vs 734. Longer agent messages are worse, not better.
- Swarm size (0/15/45/75 agents, keep two thirds): larger swarms help
  early; after ~150 evaluated programs gains fall inside bootstrap
  intervals. A larger model raises the final score consistently.
- Time budget: writing programs takes 66% of GPU time; latent reasoning
  7%, latent communication 4%, novelty checks 0.1%.

Published limitations: all agents and the summarizer must share one model
(KV caches are only readable by their source model); standard attention
only (linear-attention/state-space/hybrid models need state merging that
does not exist yet); KV memory grows linearly with agents x steps x
layers.

## 2. Model decision

Requirements for a swarm model: decoder-only transformer, standard
attention, RoPE positions (so KV blocks can be re-offset by rotation),
open weights with access to hidden states and embedding matrices, enough
coding ability for the summarizer, context >= 32K for the concatenated
summarizer cache.

The binding constraint on a 16 GB GPU is KV cache per token:
`2 * layers * KV heads * head_dim * bytes`. Candidates measured against
it (FP16):

| Model | Weights | KV/token | Verdict |
|---|---|---|---|
| Qwen3-8B (paper) | 16.4 GB | 147.5 KB | Does not fit one T4 |
| Qwen3-4B | 8.0 GB | 147.5 KB | Fits with a reduced swarm |
| Qwen2.5-Coder-3B | 6.2 GB | 36 KB | Full swarm scale, weaker math |
| **VibeThinker-3B** | 6.2 GB | **36 KB** | **Primary candidate** |
| SmolLM3-3B | 6.2 GB | 73.7 KB | Mixed RoPE/NoPE layers complicate KV rotation |
| Phi-4-mini 3.8B | 7.6 GB | 131 KB | Strong reasoning, KV too heavy |
| Nanbeige4.3-3B | 8.4 GB | 176 KB | Looped transformer, custom code, vendor claims unreproduced |
| Qwen3.5 / Sumeru-4B | — | — | Hybrid Gated DeltaNet: no per-token KV to concatenate |

VibeThinker-3B (WeiboAI) is post-trained from Qwen2.5-Coder-3B with the
identical architecture (36 layers, hidden 2048, 16 query heads, 2 KV
heads, tied embeddings, configured context 131,072), targeting verifiable
mathematical and coding reasoning. Author-reported: AIME 2026 94.3,
LiveCodeBench v6 80.2 Pass@1, IMO-AnswerBench 76.4, IFEval 93.4.
Caveats, recorded so we do not fool ourselves: multi-sample protocol at
temperature 1.0 (64 generations for math, 8 for code), no tool-calling or
agentic training, weaker general knowledge (GPQA-Diamond 70.2). None of
the caveats block swarm use: latent agents call no tools, and the
summarizer only writes programs. The summarizer's tendency to reason at
length when decoding must be constrained by format and token caps.

Hypothesis to test in the pilot benchmark: VibeThinker-3B at full swarm
scale beats Qwen3-4B at reduced swarm scale in score per GPU-hour on an
AlphaEvolve problem with a deterministic evaluator. The paper's own
scaling study makes this genuinely uncertain, which is why it is measured,
not assumed.

## 3. Hardware and backend

Current GPU source: Kaggle T4 x2 (two separate 16 GB cards, P100 retired
2026-09-15), ~30 GPU-hours/week, 12 h session cap, 20 GB saved working
disk. Two cards run five swarms each with a full model copy per card;
quota is charged per session hour, not per card.

T4 constraints that shape the implementation:

- Turing architecture: no BF16 tensor cores, no FlashAttention-2.
  Run FP16 with PyTorch SDPA.
- The latent loop and KV concatenation are implemented directly on
  Transformers cache objects, not vLLM: we need explicit control of
  per-agent caches, block rotation, and concatenation.
- Model weights are cached as a Kaggle dataset input so sessions do not
  re-download ~6 GB against the clock.
- The archive lives outside the session (returned as kernel output and
  persisted by the caller), so a queued, timed-out, or quota-starved
  session never loses prior rounds.

The backend is an interface, not a marriage: coordinator, archive, and
evaluator are local; only latent reasoning and summarizer decoding need
the GPU. A future home GPU or GPU VPS replaces Kaggle without touching
the engine.

When *not* to run a swarm: any task without a scorer. Ordinary parallel
work (audits, research, split coding) stays with ordinary subagents.
A swarm run is a batch job of minutes to hours; reading its archive is
free and local.

## 4. Improvements over the paper, in gated layers

Each layer ships only after the previous one is measured. No layer is
allowed to make the system worse on the pilot benchmark.

1. **Faithful core.** Paper architecture at full scale on VibeThinker-3B.
   Gate: pilot mechanism tests (docs/PILOT.md) plus head-to-head vs
   Qwen3-4B reduced swarm.
2. **Archive niches.** MAP-Elites-style diversity cells over program
   features, so parent selection keeps distinct families alive instead of
   collapsing onto one lineage. The paper's archive is score-only.
3. **Adaptive allocation.** A bandit over swarm types and focuses,
   allocating more swarms where measured improvement per round is highest.
4. **Evaluator-driven repair.** Summarizer output that fails syntax or
   feasibility gets one bounded repair pass with the error in context,
   instead of being discarded.
5. **Final-candidate verification.** Claim-level checking of the winning
   program's stated approach against its measured behavior before it is
   reported as a result.

## 5. Integration with Avenia Stack (later)

This repo is the engine's source of truth. Avenia Stack will integrate
only the caller layer: a skill for OpenCode/agy describing when a swarm
run is warranted, a pinned engine version in `versions.lock`, and the
launch/read-back path for GPU runs. The latent engine never runs in the
phone container; deb-arya agents launch runs and consume scored archives.

## 6. Risks and open questions

- FP16 latent trajectories on T4 vs the paper's BF16: numerical drift
  over 40 steps is unmeasured. Pilot measures hidden-state norms and
  novelty-filter separation before trusting scores.
- Summarizer format discipline from a reasoning model: measured as
  parse-failure rate per round; repair layer is the mitigation.
- Kaggle queueing and quota: runs must checkpoint the archive every
  round and resume cleanly.
- Vendor benchmark claims for every candidate model: only our own
  evaluator numbers count for decisions.
