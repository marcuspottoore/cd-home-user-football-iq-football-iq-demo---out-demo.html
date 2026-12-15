"""Auto-tagger: infer roles and assignments when no play call is available.

Big Data Bowl (and most tracking feeds) ship positions and events, not the call.
This module reconstructs a *plausible* call, using pre-snap structure wherever
possible so the grades are not simply "he went where he went":

* passer / target / ball carrier   from ball proximity at snap / arrival / handoff
* pressure                         first frame a defender is within 2 yd of the passer
* breakdown (scramble)             passer >5 yd laterally off his snap spot, or still
                                   holding the ball 4.0 s after the snap
* rushers                          DL, plus anyone who attacks the line in the first 1.5 s
* coverage call (man vs zone)      team vote: do coverage players stay attached to the
                                   receiver they aligned over in the first 1.5 s?
* man targets                      optimal matching of defenders to receivers at the snap
* zone landmarks                   Cover-2 or Cover-3 template chosen from the
                                   number of deep safeties at the snap
* run plays                        role unknown (no fit / gap data): only the
                                   call-independent metrics are graded

Everything produced here carries ``inferred=True``, and the report says so.
Coverage inference is the weakest link: pattern-match and combination coverages
will be called "zone" and graded against a generic template. Treat discipline
grades on inferred calls as a screening signal and confirm on film.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

from ..metrics._util import detect_motion_player, dist, frame, nearest
from ..models import Assignment, AssignmentKind, Event, MotionRule, Play

DL = {"DE", "DT", "NT", "DL"}
OL = {"T", "G", "C", "OT", "OG", "OL"}
FIELD_MID = 80 / 3


def infer_play(play: Play, keep_existing: bool = True) -> Play:
    snap = play.ev(Event.SNAP)
    if snap is None:
        return play
    fps = play.fps
    throw = play.ev(Event.PASS_FORWARD)
    handoff = play.ev(Event.HANDOFF)
    off = [p for p in play.tracks if play.side(p) == "offense"]
    dfn = [p for p in play.tracks if play.side(p) == "defense"]
    ball0 = play.ball[snap] if play.ball is not None else np.median([play.tracks[p][snap] for p in off], axis=0)
    los = float(ball0[0])
    rec = play.eligibles()

    # ---- offense roles ------------------------------------------------------------
    qbs = [p for p in off if play.positions.get(p) == "QB"] or off
    if play.passer_id is None and throw is not None and play.ball is not None:
        play.passer_id = nearest(play, throw, play.ball[throw], qbs)[0]
    if len(qbs) == 1 and play.passer_id is None and throw is not None:
        play.passer_id = qbs[0]
    arr = play.ev(Event.PASS_ARRIVED) or (frame(play, throw + int(1.5 * fps)) if throw is not None else None)
    if play.target_id is None and throw is not None:
        named = _target_from_description(play)
        if play.ball is not None:
            r, d = nearest(play, arr, play.ball[arr], rec)
            if d <= 3.0 and (named is None or named == r):
                play.target_id = r
        if play.target_id is None and named is not None:
            play.target_id = named
            play.meta["ball_rebuilt"] = True
    if play.meta.get("ball_rebuilt") and play.passer_id and play.ball is not None:
        # ball track disagrees with the play-by-play: rebuild the flight passer -> target
        b = play.ball.copy()
        start, end = b[throw].copy(), play.tracks[play.target_id][arr]
        start = play.tracks[play.passer_id][throw]
        for f in range(throw, play.n_frames):
            k = min(1.0, (f - throw) / max(1, arr - throw))
            b[f] = start + (end - start) * k if f <= arr else play.tracks[play.target_id][f]
        play.ball = b
    if handoff is not None and not play.meta.get("ball_carrier") and play.ball is not None:
        f = frame(play, handoff + 5)
        play.meta["ball_carrier"] = nearest(play, f, play.ball[f], off)[0]

    # ---- events tracking can't see directly -------------------------------------------
    qb = play.passer_id
    if qb is not None and throw is not None:
        qbt = play.tracks[qb]
        if Event.PRESSURE.value not in play.events:
            for f in range(snap, throw + 1):
                if nearest(play, f, qbt[f], dfn)[1] < 2.0:
                    play.events[Event.PRESSURE.value] = f
                    break
        if Event.BREAKDOWN.value not in play.events:
            for f in range(snap + int(fps), throw):
                if abs(qbt[f][1] - qbt[snap][1]) > 5.0 or (f - snap) / fps >= 4.0:
                    play.events[Event.BREAKDOWN.value] = f
                    break

    asg: dict[str, Assignment] = {}
    for p in off:
        pos = play.positions.get(p)
        if p == qb:
            asg[p] = Assignment(AssignmentKind.PASSER, inferred=True)
        elif p in rec:
            asg[p] = Assignment(AssignmentKind.ROUTE, inferred=True)
        elif pos in OL:
            asg[p] = Assignment(AssignmentKind.BLOCK, area_radius=3.0, inferred=True)

    # ---- defense ------------------------------------------------------------------------
    if throw is None:   # run / sack-before-throw: no fit data, only call-independent metrics
        for d in dfn:
            asg[d] = Assignment(AssignmentKind.UNKNOWN, motion_rule=MotionRule.UNKNOWN, inferred=True)
        play.meta["coverage_call"] = "n/a (run)"
    else:
        early = frame(play, snap + int(1.5 * fps))
        rushers = [d for d in dfn if play.positions.get(d) in DL
                   or (play.tracks[d][snap][0] - los < 3.0
                       and play.tracks[d][snap:early + 1, 0].min() < los + 0.5)]
        cover = [d for d in dfn if d not in rushers]
        depth = {d: play.tracks[d][snap][0] - los for d in cover}
        deep = [d for d in cover if depth[d] >= 9.5 and abs(play.tracks[d][snap][1] - FIELD_MID) < 14]
        under = [d for d in cover if d not in deep]
        shell = "2-high" if len(deep) >= 2 else "1-high"

        # man vs zone. Prefer a charted label (e.g. PFF's pff_manZone in newer Big
        # Data Bowl editions); otherwise vote on whether underneath defenders stay
        # attached to the receiver they aligned over through the route breaks.
        match = _match(play, snap, under, rec, max_d=9.0)
        label = str(play.meta.get("charted_man_zone", "")).lower()
        if label in ("man", "zone"):
            call = label
        else:
            call = _vote_man_zone(play, snap, throw, match)
        charted_shell = str(play.meta.get("charted_coverage", "")).lower()
        if charted_shell:
            shell = "2-high" if any(k in charted_shell for k in ("2", "quarters", "4", "6")) and "1" not in charted_shell else "1-high"
        play.meta["coverage_call"] = f"{call}, {shell}"
        if label in ("man", "zone"):
            play.meta["coverage_call"] += " (charted)"
        mover = detect_motion_player(play)

        for d in rushers:
            asg[d] = Assignment(AssignmentKind.RUSH, motion_rule=MotionRule.UNKNOWN, inferred=True)
        deep_marks, under_marks = _templates(los, shell)
        for d, lm in _match_points(play, snap, deep if call != "unknown" else [], deep_marks).items():
            asg[d] = Assignment(AssignmentKind.ZONE, landmark=lm, radius=6.0, area_radius=10.0,
                                motion_rule=MotionRule.UNKNOWN, inferred=True)
        if call == "man":
            for d in under:
                if d in match:
                    asg[d] = Assignment(AssignmentKind.MAN, target_id=match[d], radius=2.5, area_radius=6.0,
                                        motion_rule=MotionRule.TRAVEL if match[d] == mover else MotionRule.HOLD,
                                        inferred=True)
            rest = [d for d in under if d not in match]
        elif call == "zone":
            rest = under
        else:
            rest = []          # coverage unknown: grade only call-independent metrics
        for d, lm in _match_points(play, snap, rest, under_marks).items():
            asg[d] = Assignment(AssignmentKind.ZONE, landmark=lm, radius=5.0, area_radius=8.0,
                                motion_rule=MotionRule.UNKNOWN, inferred=True)
        for d in cover:   # more defenders than template spots: role unknown
            asg.setdefault(d, Assignment(AssignmentKind.UNKNOWN, motion_rule=MotionRule.UNKNOWN, inferred=True))

    if keep_existing:
        asg.update(play.assignments)
    play.assignments = asg
    play.meta["assignments_inferred"] = True
    return play


_PASS_RE = None


def _target_from_description(play: Play):
    """'T.Brady pass short left to D.Amendola ...' -> Amendola's id."""
    import re
    global _PASS_RE
    _PASS_RE = _PASS_RE or re.compile(r"pass(?: \w+){0,3} to ([A-Z][\w']*)\.\s?([A-Z][\w'\-\.]+)")
    m = _PASS_RE.search(play.meta.get("description", ""))
    names = play.meta.get("names", {})
    if not m or not names:
        return None
    init, last = m.group(1)[0], m.group(2).rstrip(".")
    for pid in play.eligibles() or [p for p in play.tracks if play.side(p) == "offense"]:
        n = names.get(pid, "").split()
        if len(n) >= 2 and n[0][0] == init and " ".join(n[1:]).replace(" ", "").startswith(last.replace(" ", "")):
            return pid
    return None


def _vote_man_zone(play: Play, snap: int, throw: int, match: dict[str, str],
                   min_window_s: float = 2.0, man_at: float = 0.75, zone_at: float = 0.55) -> str:
    """'man', 'zone' or 'unknown'. Quick throws are 'unknown': before the route
    breaks, zone defenders keep their cushion just like man defenders do."""
    if (throw - snap) / play.fps < min_window_s or not match:
        return "unknown"
    end = min(throw, snap + int(3.0 * play.fps))
    votes = []
    for d, r in match.items():
        D, R = play.tracks[d][snap:end + 1], play.tracks[r][snap:end + 1]
        ds = np.linalg.norm(D - R, axis=1)
        if ds[0] >= 9:
            continue
        dy = np.abs((D[:, 1] - D[0, 1]) - (R[:, 1] - R[0, 1]))
        # cushion may close as the route develops, but not open up
        ok = (ds <= np.maximum(3.5, ds[0] * np.linspace(1, 0.5, len(ds)) + 1.5)) & (dy < 2.5)
        votes.append(float(ok.mean()))
    if not votes:
        return "unknown"
    m = float(np.median(votes))
    return "man" if m >= man_at else "zone" if m <= zone_at else "unknown"


def _templates(los: float, shell: str):
    W = 160 / 3
    deep, under = _templates_raw(los, shell, W)
    # Red zone: the field runs out. Squeeze depths so landmarks stay inside the
    # end zone (back line at x=110), keeping deep defenders deeper than underneath.
    room = 109.0 - los
    squeeze = lambda pts, frac: [(min(x, los + room * frac), y) for x, y in pts]
    return squeeze(deep, 0.9), squeeze(under, 0.45)


def _templates_raw(los: float, shell: str, W: float):
    if shell == "2-high":
        deep = [(los + 18, W * 0.25), (los + 18, W * 0.75)]
        under = [(los + 6, 6.0), (los + 8, 20.0), (los + 10, W / 2), (los + 8, W - 20.0), (los + 6, W - 6.0)]
    else:
        deep = [(los + 17, W / 6), (los + 17, W / 2), (los + 17, W * 5 / 6)]
        under = [(los + 7, 8.0), (los + 8, 20.0), (los + 8, W - 20.0), (los + 7, W - 8.0)]
    return deep, under


def _best_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    """Min-cost matching of rows to columns (brute force when small, greedy otherwise)."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    if min(n, m) <= 7 and max(n, m) <= 8:
        best, best_c = None, np.inf
        if n <= m:
            for perm in permutations(range(m), n):
                c = sum(cost[i, j] for i, j in enumerate(perm))
                if c < best_c:
                    best, best_c = list(enumerate(perm)), c
        else:
            for perm in permutations(range(n), m):
                c = sum(cost[i, j] for j, i in enumerate(perm))
                if c < best_c:
                    best, best_c = [(i, j) for j, i in enumerate(perm)], c
        return best
    pairs, used_r, used_c = [], set(), set()
    for i, j in sorted(np.ndindex(n, m), key=lambda ij: cost[ij]):
        if i not in used_r and j not in used_c:
            pairs.append((i, j)); used_r.add(i); used_c.add(j)
    return pairs


def _match(play: Play, f: int, defenders: list[str], receivers: list[str], max_d: float) -> dict[str, str]:
    if not defenders or not receivers:
        return {}
    # weight lateral leverage more than depth: off-coverage corners are deep but over their man
    cost = np.array([[abs(play.tracks[d][f][1] - play.tracks[r][f][1]) * 1.5 +
                      abs(play.tracks[d][f][0] - play.tracks[r][f][0]) * 0.5
                      for r in receivers] for d in defenders])
    return {defenders[i]: receivers[j] for i, j in _best_assignment(cost)
            if dist(play.tracks[defenders[i]][f], play.tracks[receivers[j]][f]) <= max_d}


def _match_points(play: Play, f: int, defenders: list[str], points: list) -> dict[str, tuple]:
    if not defenders or not points:
        return {}
    cost = np.array([[dist(play.tracks[d][f], p) for p in points] for d in defenders])
    return {defenders[i]: tuple(points[j]) for i, j in _best_assignment(cost)}
