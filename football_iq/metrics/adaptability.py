"""Adaptability: once the play breaks down (scramble, busted protection,
broken route), does he find new useful work?"""
from __future__ import annotations

import numpy as np

from ..models import AssignmentKind, Event, Observation, Play
from ._util import clip01, dist, frame, nearest, separation, toward_speed

NAME = "adaptability"


def evaluate(play: Play, pid: str) -> list[Observation]:
    bd = play.ev(Event.BREAKDOWN)
    if bd is None:
        return []
    stop = play.ev(Event.PASS_FORWARD)
    end = frame(play, min([x for x in (stop, play.ev(Event.END), bd + int(3 * play.fps)) if x is not None]))
    if end - bd < 3:
        return []
    frames = range(bd + 1, end + 1)
    a = play.assignments.get(pid)

    if play.side(pid) == "defense":
        if a is not None and a.kind == AssignmentKind.RUSH and play.passer_id in play.tracks:
            qb = play.tracks[play.passer_id]
            s = float(np.mean([clip01(toward_speed(play, pid, f, qb[f]) / 5) for f in frames]))
            return [Observation(NAME, play.play_id, s, detail="chasing scrambling passer")]
        defenders = [p for p in play.tracks if play.side(p) == "defense"]
        scores = []
        for f in frames:
            open_ = [r for r in play.eligibles()
                     if nearest(play, f, play.tracks[r][f], defenders, exclude=(pid,))[1] > 3.0]
            if not open_:
                continue
            r, d = nearest(play, f, play.tracks[pid][f], open_)
            if d > 15:
                continue
            scores.append(1.0 if d <= 3 else clip01(toward_speed(play, pid, f, play.tracks[r][f]) / 4))
        if not scores:
            return []
        return [Observation(NAME, play.play_id, float(np.mean(scores)),
                            detail=f"plastered/closed on uncovered receivers {np.mean(scores):.0%} of scramble")]

    if pid in play.eligibles():
        seps = [separation(play, pid, f) for f in frames]
        s = 0.6 * clip01(np.mean(seps) / 5) + 0.4 * clip01((seps[-1] - seps[0] + 2) / 4)
        return [Observation(NAME, play.play_id, s,
                            detail=f"scramble drill: separation {seps[0]:.1f} -> {seps[-1]:.1f} yd")]
    return []
