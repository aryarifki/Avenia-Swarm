# Kaggle backend

The latent engine runs as a Kaggle batch kernel on GPU T4 x2
(two separate 16 GB cards, ~30 GPU-hours/week, 12 h session cap).
Five swarms run per card, each card holding a full model copy.

Rules learned from operating Kaggle kernels in production:

- Cache model weights as a Kaggle dataset input; never re-download
  ~6 GB inside a timed session.
- Checkpoint the candidate archive to kernel output after every round.
  A queued, timed-out, or quota-starved session must lose at most the
  round in flight, never the archive.
- FP16 only: T4 (Turing) has no BF16 tensor cores and no
  FlashAttention-2. Use PyTorch SDPA.
- Record peak VRAM and per-phase timing in every run output; estimates
  in docs/DESIGN.md are replaced by these measurements.
- Quota is charged per session hour, not per card. A run that idles
  waiting for input is burning the week's budget: kernels are batch
  jobs with all inputs decided before launch.

Kernel entry points land here with the pilot (docs/PILOT.md Phase 0).
