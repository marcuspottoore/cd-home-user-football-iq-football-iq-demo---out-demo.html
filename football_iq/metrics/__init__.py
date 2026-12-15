"""The seven processing metrics. Each module exposes NAME and
evaluate(play, player_id) -> list[Observation]."""
from . import adaptability, awareness, communication, decision, discipline, pre_snap, reaction

REGISTRY = {m.NAME: m.evaluate for m in
            (pre_snap, reaction, discipline, awareness, decision, adaptability, communication)}

LABELS = {
    "pre_snap_recognition": "Pre-snap recognition",
    "reaction_time": "Reaction time",
    "assignment_discipline": "Assignment discipline",
    "situational_awareness": "Situational awareness",
    "decision_making": "Decision-making",
    "adaptability": "Adaptability",
    "communication": "Communication",
}
