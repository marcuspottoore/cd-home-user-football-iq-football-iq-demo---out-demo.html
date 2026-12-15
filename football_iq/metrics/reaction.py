"""Reaction time: how quickly he responds once the information is available.

* Snap: time to the first purposeful movement (direction-agnostic: *where* he
  goes is graded by pre-snap recognition, *how fast* he goes is graded here).
* Throw / handoff: time to accelerate toward the ball. Only graded when he does
  end up going to the ball; going the wrong way is a decision-making failure,
  not a slow reaction, and is graded there.
"""
from __future__ import annotations

import numpy as np

from ..models import AssignmentKind, Event, Observation, Play
from ._util import dist, frame, in_box, latency_to_score, reaction_latency, unit

NAME = "reaction_time"


def evaluate(play: Play, pid: str) -> list[Observation]:
    out: list[Observation] = []
    snap = play.ev(Event.SNAP)
    if snap is not None and pid in play.assignments:
        lat = movement_onset(play, pid, snap)
        if lat is None:
            out.append(Observation(NAME, play.play_id, 0.0, 0.75, "no movement within 1.5s of snap", context="snap"))
        else:
            out.append(Observation(NAME, play.play_id, latency_to_score(lat), 0.75,
                                   f"{lat:.2f}s first movement after snap", context="snap"))

    throw, landing = play.ev(Event.PASS_FORWARD), play.ball_landing()
    if throw is not None and landing is not None and pid != play.passer_id:
        a = play.assignments.get(pid)
        rushing = a is not None and a.kind == AssignmentKind.RUSH
        relevant = (play.side(pid) == "defense" and not rushing and dist(play.tracks[pid][throw], landing) <= 15) \
            or pid == play.target_id
        if relevant:
            lat = reaction_latency(play, pid, throw, lambda f: np.asarray(landing))
            if lat is not None:
                out.append(Observation(NAME, play.play_id, latency_to_score(lat), 1.0,
                                       f"{lat:.2f}s to break on the throw", context="throw"))

    h, carrier = play.ev(Event.HANDOFF), play.meta.get("ball_carrier")
    if h is not None and carrier in play.tracks and play.side(pid) == "defense" and in_box(play, pid):
        lat = reaction_latency(play, pid, h, lambda f: play.tracks[carrier][f])
        if lat is not None:
            out.append(Observation(NAME, play.play_id, latency_to_score(lat), 1.0,
                                   f"{lat:.2f}s to trigger on the run", context="run"))
    return out


def movement_onset(play: Play, pid: str, trigger: int, horizon_s: float = 1.5,
                   rise: float = 1.0, turn_deg: float = 35.0):
    """Seconds until speed rises by `rise` yd/s or heading turns by `turn_deg`."""
    v = play.velocity(pid)
    v0 = v[trigger]
    s0 = float(np.linalg.norm(v0))
    end = frame(play, trigger + int(horizon_s * play.fps))
    for f in range(trigger + 1, end + 1):
        s = float(np.linalg.norm(v[f]))
        turned = s0 > 1.0 and s > 1.0 and float(unit(v[f]) @ unit(v0)) < np.cos(np.radians(turn_deg))
        if s >= s0 + rise or turned:
            return max(0, f - 1 - trigger) / play.fps
    return None
