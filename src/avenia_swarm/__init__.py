"""Avenia Swarm: latent agent swarms for evolutionary discovery."""

from .archive import Archive, Candidate
from .config import QWEN3_4B, VIBETHINKER_3B, ModelSpec, SwarmConfig, SwarmType
from .focuses import agent_prompts, focuses_for
from .novelty import select_novel

__all__ = [
    "Archive",
    "Candidate",
    "ModelSpec",
    "QWEN3_4B",
    "SwarmConfig",
    "SwarmType",
    "VIBETHINKER_3B",
    "agent_prompts",
    "focuses_for",
    "select_novel",
]

__version__ = "0.1.0"
