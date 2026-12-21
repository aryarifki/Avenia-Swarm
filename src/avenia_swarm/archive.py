"""Candidate archive: every scored program, kept across rounds and sessions.

The archive is the swarm's memory. It persists as JSON Lines so a run can
checkpoint after every round, survive a killed Kaggle session, and resume
without re-evaluating known programs. Duplicate programs (by exact source
hash) are rejected at insertion, matching the paper's evaluation step.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Candidate:
    program: str
    score: float
    round_index: int
    swarm_type: str
    parent_ids: list[str] = field(default_factory=list)
    description: str = ""
    log: str = ""
    refinement_steps: int = 0

    @property
    def id(self) -> str:
        return hashlib.sha256(self.program.encode("utf-8")).hexdigest()[:16]


class Archive:
    def __init__(self) -> None:
        self._by_id: dict[str, Candidate] = {}

    def __len__(self) -> int:
        return len(self._by_id)

    def add(self, candidate: Candidate) -> bool:
        """Insert a scored candidate. Returns False for an exact duplicate."""
        if candidate.id in self._by_id:
            return False
        self._by_id[candidate.id] = candidate
        return True

    def get(self, candidate_id: str) -> Candidate:
        return self._by_id[candidate_id]

    def best(self, n: int = 1) -> list[Candidate]:
        return sorted(self._by_id.values(), key=lambda c: -c.score)[:n]

    def sample(self, n: int, rng: random.Random) -> list[Candidate]:
        pool = list(self._by_id.values())
        return rng.sample(pool, min(n, len(pool)))

    def sample_from_best(self, pool_size: int, n: int, rng: random.Random) -> list[Candidate]:
        pool = self.best(pool_size)
        return rng.sample(pool, min(n, len(pool)))

    def save(self, path: str | Path) -> None:
        lines = [json.dumps(asdict(c), ensure_ascii=False) for c in self._by_id.values()]
        Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Archive":
        archive = cls()
        text = Path(path).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.strip():
                archive.add(Candidate(**json.loads(line)))
        return archive
