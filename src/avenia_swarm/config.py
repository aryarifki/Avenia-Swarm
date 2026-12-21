"""Swarm configuration.

Defaults follow SwarmEvolve (arXiv:2611.08483) at full scale, sized for
VibeThinker-3B on a 16 GB GPU. Every value here is a measured-gate
candidate: the pilot may change them, but changes land with numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SwarmType(Enum):
    REFINEMENT = "refinement"
    HYBRIDIZATION = "hybridization"
    EXPLORATION = "exploration"
    FRESH_START = "fresh_start"


# Summarizer sampling per swarm type (paper, Supplementary Table 3).
SUMMARIZER_TEMPERATURE: dict[SwarmType, float] = {
    SwarmType.REFINEMENT: 0.3,
    SwarmType.HYBRIDIZATION: 0.5,
    SwarmType.EXPLORATION: 0.8,
    SwarmType.FRESH_START: 0.8,
}


@dataclass(frozen=True)
class ModelSpec:
    """Architecture facts the engine needs for memory arithmetic."""

    name: str
    layers: int
    kv_heads: int
    head_dim: int
    hidden_size: int
    weights_gb_fp16: float

    @property
    def kv_bytes_per_token(self) -> int:
        # K and V, every layer, FP16 (2 bytes per element).
        return 2 * self.layers * self.kv_heads * self.head_dim * 2


VIBETHINKER_3B = ModelSpec(
    name="WeiboAI/VibeThinker-3B",
    layers=36,
    kv_heads=2,
    head_dim=128,
    hidden_size=2048,
    weights_gb_fp16=6.2,
)

QWEN3_4B = ModelSpec(
    name="Qwen/Qwen3-4B",
    layers=36,
    kv_heads=8,
    head_dim=128,
    hidden_size=2560,
    weights_gb_fp16=8.0,
)


@dataclass(frozen=True)
class SwarmConfig:
    model: ModelSpec = VIBETHINKER_3B
    # Swarm composition per round (paper: 4/3/2/1).
    swarms_per_round: dict[SwarmType, int] = field(
        default_factory=lambda: {
            SwarmType.REFINEMENT: 4,
            SwarmType.HYBRIDIZATION: 3,
            SwarmType.EXPLORATION: 2,
            SwarmType.FRESH_START: 1,
        }
    )
    agents_per_swarm: int = 45
    keep_per_swarm: int = 30
    latent_steps: int = 40
    # Summarizer decoding (paper, Supplementary Table 3).
    summarizer_top_p: float = 0.95
    summarizer_top_k: int = 20
    summarizer_max_new_tokens: int = 4096
    # Parameter-tuning agent (paper, Supplementary Table 3).
    param_tune_edits_per_round: int = 8
    param_tune_temperature: float = 1.0
    param_tune_max_new_tokens: int = 24
    # A program may be refined at most this many times (paper).
    max_refinement_steps: int = 20

    def __post_init__(self) -> None:
        if not 0 < self.keep_per_swarm <= self.agents_per_swarm:
            raise ValueError("keep_per_swarm must be in (0, agents_per_swarm]")
        if self.latent_steps <= 0:
            raise ValueError("latent_steps must be positive")
        if sum(self.swarms_per_round.values()) <= 0:
            raise ValueError("at least one swarm per round is required")

    @property
    def total_swarms(self) -> int:
        return sum(self.swarms_per_round.values())

    @property
    def total_agents(self) -> int:
        return self.total_swarms * self.agents_per_swarm

    def summarizer_temperature(self, swarm_type: SwarmType) -> float:
        return SUMMARIZER_TEMPERATURE[swarm_type]
