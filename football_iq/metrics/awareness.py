"""Situational awareness: does he recognize motion/shifts and mismatches and
adjust the way the call says to?"""
from __future__ import annotations

import math

from ..models import AssignmentKind, Event, MotionRule, Observation, Play
from ._util import clip01, detect_motion_player, dist, frame, los_x

NAME = "situational_awareness"


def evaluate(play: Play, pid: str) -> list[Observation]:
    a = play.assignments.get(pid)
    if a is None:
        return []
    out: list[Observation] = []
    pos = play.tracks[pid]
    snap = play.ev(Event.SNAP)
    ms = play.ev(Event.MOTION_START)
    mover = detect_motion_player(play)

    # 1) Motion response
    if ms is not None and snap is not None and mover is not None and mover != pid and play.side(pid) == "defense":
        me = frame(play, play.ev(Event.MOTION_END) or snap)
        dy_p = pos[me][1] - pos[ms][1]
        dy_m = play.tracks[mover][me][1] - play.tracks[mover][ms][1]
        rule = a.motion_rule
        if rule == MotionRule.UNKNOWN:
            pass
        elif rule == MotionRule.TRAVEL:
            dy_p = pos[snap][1] - pos[ms][1]   # allow him to finish the trip by the snap
            s = clip01(1 - abs(dy_p - dy_m) / max(abs(dy_m), 2.0))
            out.append(Observation(NAME, play.play_id, s,
                                   detail=f"travelled {dy_p:+.1f} yd with motion ({dy_m:+.1f})"))
        elif rule == MotionRule.BUMP and a.post_motion_alignment is not None:
            err = dist(pos[snap], a.post_motion_alignment)
            out.append(Observation(NAME, play.play_id, math.exp(-err / 2.0),
                                   detail=f"bumped to {err:.1f} yd from post-motion spot"))
        else:  # HOLD: chasing motion you aren't responsible for is a bust
            moved = dist(pos[ms], pos[me])
            out.append(Observation(NAME, play.play_id, math.exp(-max(0.0, moved - 1.0) / 2.0),
                                   weight=0.5, detail=f"held vs motion (moved {moved:.1f} yd)"))

    # 2) Mismatch recognition: cushion vs. a faster man-coverage target
    if (a.kind == AssignmentKind.MAN and snap is not None and a.target_id in play.tracks
            and pid in play.top_speed and a.target_id in play.top_speed):
        gap = play.top_speed[a.target_id] - play.top_speed[pid]
        los = los_x(play)
        room = 110.0 - los if los is not None else 99.0     # no cushion to give near the goal line
        if gap > 0.5 and room > 20:
            expected = 3.0 + 3.0 * min(gap, 1.5)
            cushion = abs(pos[snap][0] - play.tracks[a.target_id][snap][0])
            out.append(Observation(NAME, play.play_id, clip01(cushion / expected), weight=0.5,
                                   detail=f"{cushion:.1f} yd cushion vs +{gap:.1f} yd/s receiver (want {expected:.1f})"))
    return out
