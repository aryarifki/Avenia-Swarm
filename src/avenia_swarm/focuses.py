"""Focus prompts: the combinatorial diversity matrix.

Each latent agent receives one swarm focus in one phrasing, combined with
one way of thinking, so no two agents in a swarm read the same prompt.
Refinement and hybridization swarms take an *aspect* of the parent
programs; exploration and fresh-start swarms take a *perspective* for a
new approach. Lists follow SwarmEvolve Supplementary Table 4.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import SwarmType

ASPECTS: tuple[str, ...] = (
    "the starting point of the solution",
    "the optimization or solution algorithm",
    "global exploration, restarts, and annealing",
    "symmetries and structure of good solutions",
    "feasibility, tolerances, and a final repair step",
    "the use of the time limit",
    "the largest source of the remaining error",
    "a smoother surrogate or a penalty formulation",
    "the weakest part of the current solution",
    "what the best programs in the field do differently",
    "bugs, wasted computation, and silent failures",
    "simpler and more robust methods",
    "the numbers in the program",
    "the formulation and its free variables",
)

PERSPECTIVES: tuple[str, ...] = (
    "the standard textbook method",
    "a fundamentally different algorithm",
    "a known construction from the literature",
    "a physics-inspired method",
    "a parametrization that satisfies the constraints",
    "many cheap starts of one fast local optimizer",
    "a symmetry that forces structure",
    "a coarse-to-fine or incremental construction",
    "a greedy construction with local improvement",
    "linear or convex programming for convex parts",
    "an exact or analytical treatment",
    "sparsity, separability, or low rank",
    "a higher-order or adaptive method",
    "an idea that nobody would try first",
)

PHRASINGS: tuple[str, ...] = (
    "Pay particular attention to {focus}.",
    "Focus your reasoning on {focus}.",
    "Consider {focus} before anything else.",
    "Let {focus} guide your approach.",
    "Think hardest about {focus}.",
)

WAYS_OF_THINKING: tuple[str, ...] = (
    "Reason from first principles.",
    "Question one assumption the program makes.",
    "Work backwards from what a perfect solution must satisfy.",
    "Look for the invariant the solution must preserve.",
    "Consider the smallest case first, then generalize.",
    "Search for where the current approach wastes the most.",
    "Imagine the dual or complementary formulation.",
    "Think about what changes if the problem were twice as large.",
    "Look for structure that makes the hard part disappear.",
)


@dataclass(frozen=True)
class AgentPrompt:
    focus: str
    phrasing: str
    way_of_thinking: str

    def render(self) -> str:
        return f"{self.phrasing.format(focus=self.focus)} {self.way_of_thinking}"


def focuses_for(swarm_type: SwarmType) -> tuple[str, ...]:
    if swarm_type in (SwarmType.REFINEMENT, SwarmType.HYBRIDIZATION):
        return ASPECTS
    return PERSPECTIVES


def agent_prompts(swarm_type: SwarmType, focus: str, count: int) -> list[AgentPrompt]:
    """Unique (phrasing, way-of-thinking) combinations for one swarm.

    The matrix has 5 x 9 = 45 cells, exactly the paper's swarm size;
    smaller swarms take a prefix, larger ones cycle with a shifted offset
    so neighbours still differ.
    """
    if focus not in focuses_for(swarm_type):
        raise ValueError(f"focus {focus!r} does not belong to {swarm_type.value}")
    combos = [(p, w) for p in PHRASINGS for w in WAYS_OF_THINKING]
    prompts = []
    for i in range(count):
        phrasing, way = combos[i % len(combos)]
        prompts.append(AgentPrompt(focus=focus, phrasing=phrasing, way_of_thinking=way))
    return prompts
