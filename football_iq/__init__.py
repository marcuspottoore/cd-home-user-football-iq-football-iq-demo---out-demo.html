"""Football IQ: grade how players process the game from All-22 / tracking data."""
from .models import Assignment, AssignmentKind, CommEvent, Event, MotionRule, Observation, Play  # noqa: F401
from .scoring import evaluate_all, evaluate_player  # noqa: F401

__version__ = "0.1.0"
