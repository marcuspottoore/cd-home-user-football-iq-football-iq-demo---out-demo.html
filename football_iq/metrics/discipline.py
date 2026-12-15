"""Assignment discipline: does he stay on his actual responsibility through
the designed phase of the play (snap -> throw / breakdown / handoff)?"""
from __future__ import annotations

import math

import numpy as np

from ..models import AssignmentKind, Event, Observation, Play
from ._util import clip01, dist, frame, post_snap_end, unit

NAME = "assignment_discipline"


def evaluate(play: Play, pid: str) -> list[Observation]:
    a = play.assignments.get(pid)
    snap = play.ev(Event.SNAP)
    if a is None or snap is None:
        return []
    end = post_snap_end(play)
    if end - snap < 3:
        return []
    pos = play.tracks[pid]
    # Skip the first 0.5s: the first step is graded under pre-snap recognition,
    # so a misread isn't double-counted as indiscipline.
    frames = range(snap + max(1, int(0.5 * play.fps)), end + 1)

    if a.kind == AssignmentKind.ROUTE and a.waypoints:
        errs, start = [], snap
        for wp in a.waypoints:
            d = np.linalg.norm(pos[start:end + 1] - np.asarray(wp), axis=1)
            i = int(np.argmin(d))
            errs.append(float(d[i]))
            start = start + i
        s = float(np.mean([math.exp(-e / 1.5) for e in errs]))
        return [Observation(NAME, play.play_id, s,
                            detail=f"route landmarks missed by {np.mean(errs):.1f} yd avg")]

    if a.kind == AssignmentKind.RUSH and play.passer_id in play.tracks:
        qb = play.tracks[play.passer_id]
        closing = [dist(pos[f], qb[f]) < dist(pos[f - 1], qb[f - 1]) for f in frames]
        s = float(np.mean(closing))
        return [Observation(NAME, play.play_id, s, detail=f"closing on passer {s:.0%} of rush")]

    if a.kind in (AssignmentKind.MAN, AssignmentKind.BLOCK) and a.target_id in play.tracks:
        ref = lambda f: play.tracks[a.target_id][f]
        what = f"on {play.name(a.target_id)}"
    elif a.landmark is not None:
        ref = lambda f: a.landmark
        what = "in zone"
    else:
        return []

    # Per frame: full credit if within tolerance; otherwise credit for *working
    # back* to the responsibility (heading at it). Losing a step to a faster man
    # while staying on him is athleticism, not indiscipline; drifting off him is.
    r = max(a.radius, 0.5)
    vel = play.velocity(pid)
    d = np.array([dist(pos[f], ref(f)) for f in frames])
    is_man = a.kind == AssignmentKind.MAN and a.target_id in play.tracks
    if is_man:
        # Off-man: the snap cushion is legal and closes as the route develops.
        cushion = max(0.0, dist(pos[snap], ref(snap)) - r)
        rf = np.array([r + cushion * max(0.0, 1 - (f - snap) / (2.0 * play.fps)) for f in frames])
        tvel = play.velocity(a.target_id)
    else:
        rf = np.full(len(d), r)
    prox = np.exp(-np.maximum(0.0, d - rf) / r)

    def heading_ok(f):
        if np.linalg.norm(vel[f]) <= 1.0:
            return 0.0
        c = float(unit(vel[f]) @ unit(np.asarray(ref(f)) - pos[f]))
        if is_man and np.linalg.norm(tvel[f]) > 1.0:
            c = max(c, float(unit(vel[f]) @ unit(tvel[f])))   # mirroring his man counts
        return clip01((c - 0.5) / 0.5)
    intent = np.array([heading_ok(f) for f in frames])
    per = np.maximum(prox, 0.9 * intent)
    inside = float(np.mean(d <= rf))
    return [Observation(NAME, play.play_id, float(per.mean()),
                        detail=f"{what} {inside:.0%} of frames, working to it {np.mean(per):.0%} (max drift {d.max():.1f} yd)")]
