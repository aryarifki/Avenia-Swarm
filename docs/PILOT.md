# Pilot protocol

The pilot exists to fail cheaply. No scale-up, no capability claim, and no
Avenia Stack integration until every gate below passes with measurements
recorded in this repository.

## Phase 0 — mechanism proof (one Kaggle session, small)

One swarm, 12 latent agents, VibeThinker-3B FP16 on one T4. Four gates:

1. **Latent loop runs.** 40 latent steps per agent complete; hidden-state
   norms stay finite and bounded (record min/max/mean per step). A norm
   explosion or collapse fails the gate.
2. **Novelty filter separates.** Mean hidden states of agents with
   different focuses are measurably farther apart (cosine distance) than
   agents sharing a focus, and farthest-point selection keeps agents from
   every focus cluster. Record the distance matrix summary.
3. **KV concatenation is correct.** Plant a fact that exists only inside
   one latent agent's context (never in the summarizer prompt, problem
   statement, or parent program). The summarizer must use that fact in
   its output. This is the RoPE-rotation correctness test: if block
   offsets are wrong, the summarizer reads noise and the fact is lost.
   Run the negative control too: same setup with the agent's cache
   removed, fact must disappear.
4. **Budget is measured.** Peak VRAM, seconds per phase (agent batch,
   filter, summarizer decode), and tokens decoded. These numbers replace
   every estimate in DESIGN.md.

## Phase 1 — head-to-head (the model decision)

One AlphaEvolve problem with a deterministic evaluator (candidate:
circle packing in a square, or an autocorrelation inequality), fixed
initial program, fixed wall-clock budget per contender, same evaluator.

- Contender A: VibeThinker-3B, full scale (10 swarms x 45 agents, keep 30).
- Contender B: Qwen3-4B, reduced scale that fits one T4 (agents per
  swarm set by Phase 0 VRAM measurements).

Record per contender: best score vs time, programs evaluated, parse
failures, peak VRAM, quota minutes consumed. Decision rule, fixed in
advance: the winner is the higher best score at equal wall-clock; a tie
goes to the cheaper KV footprint (more headroom for later layers).

## Phase 2 — faithful core at scale

Winner model, full round loop with archive persistence across sessions,
parameter-tuning agent, and checkpoint/resume. Gate: a multi-round run
resumed after a killed session continues from the archive without
re-evaluating known programs, and best score improves over rounds on the
Phase 1 problem.

## Reporting

Every phase writes its raw numbers into `docs/results/` in this repo,
including failures. A gate that fails stops the line: fix the mechanism,
rerun the phase, and only then proceed. Scores from model vendors'
benchmarks are never reported as our results.
