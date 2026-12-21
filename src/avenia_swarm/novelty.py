"""Novelty filter: keep the most distinct latent agents in a swarm.

Each agent is represented by its mean hidden state over its latent steps.
States are centered on the swarm mean and normalized; greedy
farthest-point selection in cosine distance, seeded with the agent
closest to the mean, keeps the requested number (SwarmEvolve, eq. 4-5).

Pure Python on sequences of floats, so the selection logic is testable
without a GPU. The engine feeds it mean hidden states from the model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Vector = Sequence[float]


def _centered_unit_vectors(states: Sequence[Vector]) -> list[list[float]]:
    if not states:
        return []
    dim = len(states[0])
    if any(len(s) != dim for s in states):
        raise ValueError("all hidden states must share one dimension")
    mean = [sum(s[d] for s in states) / len(states) for d in range(dim)]
    units: list[list[float]] = []
    for s in states:
        centered = [s[d] - mean[d] for d in range(dim)]
        norm = math.sqrt(sum(x * x for x in centered))
        if norm == 0.0:
            # Agent identical to the swarm mean: direction undefined.
            # Represent it as the zero vector; its cosine distance to
            # everything is 1 by the convention in _cosine_distance.
            units.append([0.0] * dim)
        else:
            units.append([x / norm for x in centered])
    return units


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    # Zero vectors (agent at the mean) have dot 0 with everything.
    return 1.0 - max(-1.0, min(1.0, dot))


def select_novel(states: Sequence[Vector], keep: int) -> list[int]:
    """Indices of the `keep` most distinct agents, in selection order.

    The first selected index is the agent closest to the swarm mean
    (the paper's seed); each next index maximizes its minimum cosine
    distance to the already selected set. Ties break to the lowest index
    so selection is deterministic.
    """
    n = len(states)
    if keep <= 0:
        return []
    if keep >= n:
        return list(range(n))
    units = _centered_unit_vectors(states)

    # Seed: closest to the mean = smallest centered norm before
    # normalization, i.e. the zero vector if one exists, else the agent
    # whose unit vector is most aligned with the average direction.
    dim = len(states[0])
    mean = [sum(s[d] for s in states) / n for d in range(dim)]
    seed = min(
        range(n),
        key=lambda i: (sum((states[i][d] - mean[d]) ** 2 for d in range(dim)), i),
    )
    selected = [seed]
    min_dist = [_cosine_distance(units[i], units[seed]) for i in range(n)]
    min_dist[seed] = -1.0
    while len(selected) < keep:
        nxt = max(range(n), key=lambda i: (min_dist[i], -i))
        selected.append(nxt)
        min_dist[nxt] = -1.0
        for i in range(n):
            if min_dist[i] >= 0.0:
                d = _cosine_distance(units[i], units[nxt])
                if d < min_dist[i]:
                    min_dist[i] = d
    return selected
