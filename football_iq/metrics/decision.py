"""Decision-making: at the moment of decision, did he pick the right action?

* Passer: chosen target vs. the best available option (separation-weighted).
* Defender: after the throw / handoff, did he commit toward the ball or a decoy?
Decisions made after a PRESSURE event are up-weighted (decisions *under pressure*).
"""
from __future__ import annotations

import numpy as np

from ..models import AssignmentKind, Event, Observation, Play
from ._util import cos_to_score, dist, frame, in_box, separation, unit

NAME = "decision_making"


def evaluate(play: Play, pid: str) -> list[Observation]:
    out: list[Observation] = []
    throw = play.ev(Event.PASS_FORWARD)
    pressure = play.ev(Event.PRESSURE)
    under = pressure is not None and throw is not None and pressure <= throw
    w = 1.5 if under else 1.0
    tag = " under pressure" if under else ""

    if pid == play.passer_id and throw is not None and play.target_id:
        vals = {}
        qb = play.tracks[pid][throw]
        for r in play.eligibles():
            sep = min(separation(play, r, throw), 6.0) / 6.0
            depth_pen = 1 - 0.01 * max(0.0, dist(qb, play.tracks[r][throw]) - 15)
            vals[r] = sep * depth_pen
        if vals and max(vals.values()) > 0:
            best = max(vals, key=vals.get)
            s = vals.get(play.target_id, 0.0) / vals[best]
            out.append(Observation(NAME, play.play_id, s, w,
                                   f"threw to {play.name(play.target_id)} (best: {play.name(best)}){tag}", context="pass"))
        return out

    if play.side(pid) != "defense":
        return out

    landing = play.ball_landing()
    a = play.assignments.get(pid)
    if throw is not None and landing is not None and not (a and a.kind == AssignmentKind.RUSH):
        o = _commit(play, pid, throw, lambda f: np.asarray(landing), "the throw", w, tag, "throw")
        if o:
            out.append(o)

    h, carrier = play.ev(Event.HANDOFF), play.meta.get("ball_carrier")
    if h is not None and carrier in play.tracks and in_box(play, pid):
        o = _commit(play, pid, h, lambda f: play.tracks[carrier][f], "the run", 1.0, "", "run")
        if o:
            out.append(o)
    return out


def _commit(play, pid, f0, point_fn, what, w, tag, ctx, range_yd=15.0, window_s=0.8):
    pos = play.tracks[pid]
    if dist(pos[f0], point_fn(f0)) > range_yd:
        return None  # not in position to make a play; not his decision to grade
    # Judge where he is *heading* once he's had time to process, not raw
    # displacement (which is mostly momentum from before the decision).
    f1 = frame(play, f0 + int(window_s * play.fps))
    v = play.velocity(pid)[f1]
    if np.linalg.norm(v) < 1.0:
        return Observation(NAME, play.play_id, 0.1, w, f"froze on {what}{tag}", context=ctx)
    cos = float(unit(v) @ unit(point_fn(f1) - pos[f1]))
    # Which opponent did he actually commit to?
    opp = [p for p in play.opponents(pid)]
    ahead = pos[f1] + unit(v) * 5
    chased = min(opp, key=lambda p: dist(play.tracks[p][f1], ahead)) if opp else "?"
    return Observation(NAME, play.play_id, cos_to_score(cos), w,
                       f"committed toward {play.name(chased)} on {what}{tag} (cos {cos:+.2f})", context=ctx)
