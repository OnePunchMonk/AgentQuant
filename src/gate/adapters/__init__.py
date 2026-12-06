"""External experiment importers (#48 M1/M2) and trajectory reward adapters."""

from .autoresearch import import_autoresearch_trial
from .openevolve import import_openevolve_trial
from .whitecircle import (
    TrajectoryScore,
    WhiteCircleNotConfigured,
    WhiteCircleScorer,
    apply_trajectory_guard,
    make_whitecircle_guard,
    messages_to_events,
    policy_to_trajectory,
)

__all__ = [
    "import_autoresearch_trial",
    "import_openevolve_trial",
    "TrajectoryScore",
    "WhiteCircleNotConfigured",
    "WhiteCircleScorer",
    "apply_trajectory_guard",
    "make_whitecircle_guard",
    "messages_to_events",
    "policy_to_trajectory",
]
