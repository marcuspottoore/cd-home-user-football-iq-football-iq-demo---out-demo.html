"""Shared kinematics helpers for metric computation."""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from ..models import AssignmentKind, Event, Play, Point

TRACKED_HUMAN_FLOOR_S = 0.15   # below this a "reaction" is anticipation or noise


def dist(a, b) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v, dtype=float)


def clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def cos_to_score(cos: float) -> float:
    """Map heading agreement to 0..1. Perpendicular (cos 0) earns a little
    credit (a defender squaring up is not wholly wrong); backwards earns none."""
    return clip01((cos + 0.2) / 1.2)


def latency_to_score(latency_s: float) -> float:
    """0.15s ≈ 1.0, 0.5s ≈ 0.42, 1.0s ≈ 0.12."""
    return float(math.exp(-max(0.0, latency_s - TRACKED_HUMAN_FLOOR_S) / 0.4))


def frame(play: Play, f: Optional[int]) -> Optional[int]:
    if f is None:
        return None
    return int(min(max(f, 0), play.n_frames - 1))


def post_snap_end(play: Play) -> int:
    """End of the 'as-designed' phase: the earliest of throw / breakdown / handoff+1s / end."""
    cands = [play.ev(Event.PASS_FORWARD), play.ev(Event.BREAKDOWN), play.ev(Event.END)]
    h = play.ev(Event.HANDOFF)
    if h is not None:
        cands.append(h + int(play.fps))
    cands = [c for c in cands if c is not None]
    return frame(play, min(cands) if cands else play.n_frames - 1)


def responsibility_point(play: Play, pid: str, f: int) -> Optional[np.ndarray]:
    """Where the player *should* be heading at frame f, per his assignment."""
    a = play.assignments.get(pid)
    if a is None:
        return None
    f = frame(play, f)
    if a.kind in (AssignmentKind.MAN, AssignmentKind.BLOCK) and a.target_id in play.tracks:
        return play.tracks[a.target_id][f]
    if a.kind in (AssignmentKind.ZONE, AssignmentKind.GAP) and a.landmark is not None:
        return np.asarray(a.landmark, dtype=float)
    if a.kind == AssignmentKind.ROUTE and a.waypoints:
        return np.asarray(a.waypoints[0], dtype=float)
    if a.kind == AssignmentKind.RUSH and play.passer_id in play.tracks:
        return play.tracks[play.passer_id][f]
    return None


def toward_speed(play: Play, pid: str, f: int, point) -> float:
    """Component of the player's velocity (yd/s) pointed at `point`."""
    v = play.velocity(pid)[f]
    d = unit(np.asarray(point, dtype=float) - play.tracks[pid][f])
    return float(v @ d)


def reaction_latency(play: Play, pid: str, trigger: int,
                     point_fn: Callable[[int], np.ndarray],
                     horizon_s: float = 2.0, rise: float = 1.5,
                     already_moving: float = 4.0) -> Optional[float]:
    """Seconds from `trigger` until the player measurably accelerates toward
    point_fn(f). Returns 0 if he was already flowing there at full speed,
    None if he never reacts inside the horizon."""
    v0 = toward_speed(play, pid, trigger, point_fn(trigger))
    if v0 >= already_moving:
        return 0.0
    end = frame(play, trigger + int(horizon_s * play.fps))
    for f in range(trigger + 1, end + 1):
        vt = toward_speed(play, pid, f, point_fn(f))
        if vt >= v0 + rise and vt >= 2.0:
            # attribute the reaction to the frame the acceleration began
            return (f - 1 - trigger) / play.fps if f - 1 > trigger else 0.0
    return None


def nearest(play: Play, f: int, point, pool: list[str], exclude: tuple[str, ...] = ()) -> tuple[Optional[str], float]:
    best, bd = None, float("inf")
    for p in pool:
        if p in exclude:
            continue
        d = dist(play.tracks[p][f], point)
        if d < bd:
            best, bd = p, d
    return best, bd


def separation(play: Play, receiver: str, f: int) -> float:
    defenders = [p for p in play.tracks if play.side(p) == "defense"]
    return nearest(play, f, play.tracks[receiver][f], defenders)[1]


def detect_motion_player(play: Play) -> Optional[str]:
    if "motion_player" in play.meta:
        return play.meta["motion_player"]
    ms = play.ev(Event.MOTION_START)
    if ms is None:
        return None
    me = play.ev(Event.MOTION_END) or play.ev(Event.SNAP)
    best, bd = None, 0.0
    for p in play.tracks:
        if play.side(p) != "offense":
            continue
        d = dist(play.tracks[p][ms], play.tracks[p][me])
        if d > bd:
            best, bd = p, d
    return best if bd >= 2.0 else None


def in_box(play: Play, pid: str, depth: float = 7.0, width: float = 8.0) -> bool:
    """Was the defender in the box at the snap (where run fits are his job)?"""
    snap = play.ev(Event.SNAP)
    if snap is None:
        return False
    p = play.tracks[pid][snap]
    if play.ball is not None:
        b = play.ball[snap]
    else:
        off = [q for q in play.tracks if play.side(q) == "offense"]
        b = np.median([play.tracks[q][snap] for q in off], axis=0)
    return (p[0] - b[0]) <= depth and abs(p[1] - b[1]) <= width


def los_x(play: Play) -> Optional[float]:
    snap = play.ev(Event.SNAP)
    if snap is None:
        return None
    if play.ball is not None:
        return float(play.ball[snap][0])
    off = [q for q in play.tracks if play.side(q) == "offense"]
    return float(np.median([play.tracks[q][snap][0] for q in off]))
