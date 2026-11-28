"""Multi-agent orchestration and verification roles."""

from verified_ai.agents.baseline import SingleAgentBaseline
from verified_ai.agents.consensus import MultiAgentConsensus, calibrate_confidence
from verified_ai.agents.scout_agent import VerifiedRepoScout

__all__ = [
    "MultiAgentConsensus",
    "SingleAgentBaseline",
    "VerifiedRepoScout",
    "calibrate_confidence",
]
