"""Multi-agent orchestration and verification roles."""

from verified_ai.agents.baseline import SingleAgentBaseline
from verified_ai.agents.consensus import MultiAgentConsensus, calibrate_confidence

__all__ = [
    "MultiAgentConsensus",
    "SingleAgentBaseline",
    "calibrate_confidence",
]
