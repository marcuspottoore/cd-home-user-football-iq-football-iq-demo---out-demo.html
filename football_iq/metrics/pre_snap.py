"""Pre-snap recognition: did he read the formation and get to the right spot,
and did his first step after the snap go where the call says it should?"""
from __future__ import annotations

import math

import numpy as np

from ..models import AssignmentKind, Event, Observation, Play
from ._util import cos_to_score, dist, frame, responsibility_point, unit

NAME = "pre_snap_recognition"


def evaluate(play: Play, pid: str) -> list[Observation]:
    a = play.assignments.get(pid)
    snap = play.ev(Event.SNAP)
    if a is None or snap is None:
        return []
    pos = play.tracks[pid]
    out: list[Observation] = []

    # 1) Alignment vs. the call, judged before any motion muddies it.
    if a.alignment is not None:
        check = play.ev(Event.MOTION_START)
        check = frame(play, (check - 1) if check is not None else snap)
        err = dist(pos[check], a.alignment)
        s_align = math.exp(-err / 2.0)
        s_time, t_txt = None, ""
        ls = play.ev(Event.LINE_SET)
        if ls is not None and ls < check:
            d = np.linalg.norm(pos[ls:check + 1] - np.asarray(a.alignment), axis=1)
            settled = [i for i in range(len(d)) if d[i] <= 1.0 and np.all(d[i:] <= 1.5)]
            if settled:
                t = settled[0] / play.fps
                s_time, t_txt = math.exp(-t / 1.5), f", settled {t:.1f}s after line set"
            else:
                s_time, t_txt = 0.0, ", never settled"
        score = s_align if s_time is None else 0.75 * s_align + 0.25 * s_time
        out.append(Observation(NAME, play.play_id, score,
                               detail=f"alignment {err:.1f} yd off the call{t_txt}", context="alignment"))

    # 2) First-step diagnosis: direction of the first 0.5s vs. the correct point.
    k = max(2, int(0.5 * play.fps))
    end = frame(play, snap + k)
    disp = pos[end] - pos[snap]
    if np.linalg.norm(disp) < 0.3:
        return out
    if a.kind == AssignmentKind.MAN and a.target_id in play.tracks:
        # Man coverage: the right first step *mirrors* the receiver's release
        # (bail/pedal with a vertical stem, drive on a quick in-breaker), it is
        # not "run at where he is" -- that's a downhill step for a deep corner.
        tgt = play.tracks[a.target_id]
        want = tgt[end] - tgt[snap]
        want = want if np.linalg.norm(want) >= 0.3 else tgt[end] - pos[snap]
    else:
        target = responsibility_point(play, pid, end)
        want = None if target is None else target - pos[snap]
    if want is not None:
        cos = float(unit(disp) @ unit(want))
        out.append(Observation(NAME, play.play_id, cos_to_score(cos), weight=0.75,
                               detail=f"first step {math.degrees(math.acos(max(-1, min(1, cos)))):.0f}° off correct path", context="first_step"))
    return out
