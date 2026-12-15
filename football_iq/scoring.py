"""Aggregate per-play observations into player grades.

Small samples are the norm in film study (a player may see motion on six snaps
in a game), so every grade is shrunk toward a neutral prior in proportion to how
little evidence there is, and reported with an uncertainty band and sample size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .metrics import LABELS, REGISTRY
from .models import Observation, Play

DEFAULT_WEIGHTS = {
    "pre_snap_recognition": 1.0,
    "reaction_time": 1.0,
    "assignment_discipline": 1.25,
    "situational_awareness": 1.0,
    "decision_making": 1.25,
    "adaptability": 1.0,
    "communication": 0.75,
}


@dataclass
class MetricGrade:
    metric: str
    score: float              # 0-100, shrunk
    raw: float                # 0-100, unshrunk weighted mean
    stderr: float             # 0-100 scale
    n: int                    # graded opportunities
    evidence: float           # sum of weights
    percentile: Optional[float] = None

    @property
    def label(self) -> str:
        return LABELS.get(self.metric, self.metric)

    @property
    def reliability(self) -> str:
        return "high" if self.evidence >= 12 else "medium" if self.evidence >= 5 else "low"


@dataclass
class PlayerReport:
    player_id: str
    position: str
    plays: int
    grades: dict[str, MetricGrade]
    composite: float
    observations: list[Observation] = field(default_factory=list)
    composite_percentile: Optional[float] = None
    name: str = ""
    team: str = ""

    @property
    def group(self) -> str:
        return POSITION_GROUPS.get(self.position, self.position)

    def worst_reps(self, metric: str, k: int = 3) -> list[Observation]:
        obs = [o for o in self.observations if o.metric == metric]
        return sorted(obs, key=lambda o: o.score)[:k]


def observe(play: Play, pid: str, metrics: Iterable[str] | None = None) -> list[Observation]:
    out = []
    for name in metrics or REGISTRY:
        out.extend(REGISTRY[name](play, pid))
    return out


def grade(observations: list[Observation], metric: str, prior: float = 0.5, k: float = 3.0) -> MetricGrade:
    obs = [o for o in observations if o.metric == metric]
    W = sum(o.weight for o in obs)
    if W == 0:
        return MetricGrade(metric, prior * 100, float("nan"), float("nan"), 0, 0.0)
    mean = sum(o.weight * o.score for o in obs) / W
    shrunk = (W * mean + k * prior) / (W + k)
    var = sum(o.weight * (o.score - mean) ** 2 for o in obs) / W
    se = math.sqrt((var + 0.02) / (W + k))   # floor so n=1 isn't falsely certain
    return MetricGrade(metric, 100 * shrunk, 100 * mean, 100 * se, len(obs), W)


POSITION_GROUPS = {
    "CB": "DB", "FS": "DB", "SS": "DB", "S": "DB", "DB": "DB", "SAF": "DB", "NB": "DB",
    "ILB": "LB", "OLB": "LB", "MLB": "LB", "LB": "LB",
    "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
    "T": "OL", "G": "OL", "C": "OL", "OT": "OL", "OG": "OL", "OL": "OL",
    "WR": "WR", "TE": "TE", "RB": "RB", "FB": "RB", "HB": "RB", "QB": "QB",
}


def evaluate_player(plays: list[Play], pid: str, weights: dict[str, float] | None = None,
                    observations: list[Observation] | None = None) -> PlayerReport:
    weights = weights or DEFAULT_WEIGHTS
    obs: list[Observation] = [] if observations is None else observations
    position, n = "?", 0
    for p in plays:
        if pid not in p.tracks:
            continue
        n += 1
        position = p.positions.get(pid, position)
        if observations is None:
            obs.extend(observe(p, pid))
    grades = {m: grade(obs, m) for m in REGISTRY}
    # composite: weight each metric by its importance *and* how much evidence backs it
    num = den = 0.0
    for m, g in grades.items():
        w = weights.get(m, 1.0) * (g.evidence / (g.evidence + 3.0))
        num += w * g.score
        den += w
    composite = num / den if den else 50.0
    return PlayerReport(pid, position, n, grades, composite, obs)


def evaluate_all(plays: list[Play], player_ids: list[str] | None = None,
                 normalize: str | None = None, min_pool: int = 25,
                 min_players: int = 6) -> list[PlayerReport]:
    """Grade every player. normalize="position" re-scores each rep as its
    percentile among reps of the same metric and context (e.g. reaction to the
    snap) by players in the same position group across the dataset, so a corner
    who reads before he moves isn't graded against a guard firing off the ball.
    Pools with fewer than `min_pool` reps or `min_players` players keep their
    absolute scores (two QBs are not a peer group)."""
    ids = player_ids or sorted({pid for p in plays for pid in p.assignments})
    per = {pid: [] for pid in ids}
    pos = {}
    for p in plays:
        for pid in ids:
            if pid in p.tracks:
                pos[pid] = p.positions.get(pid, pos.get(pid, "?"))
                per[pid].extend(observe(p, pid))
    if normalize == "position":
        pools: dict[tuple, list[Observation]] = {}
        for pid, obs in per.items():
            g = POSITION_GROUPS.get(pos.get(pid, "?"), pos.get(pid, "?"))
            for o in obs:
                pools.setdefault((o.metric, o.context, g), []).append((pid, o))
        for pool in pools.values():
            if len(pool) < min_pool or len({pid for pid, _ in pool}) < min_players:
                continue
            pool = [o for _, o in pool]
            vals = sorted(o.score for o in pool)
            import bisect
            for o in pool:
                lo, hi = bisect.bisect_left(vals, o.score), bisect.bisect_right(vals, o.score)
                o.score = ((lo + hi) / 2) / len(vals)
    reports = [evaluate_player(plays, pid, observations=per[pid]) for pid in ids]
    add_percentiles(reports)
    return reports


def add_percentiles(reports: list[PlayerReport]) -> None:
    """Percentiles within position group (needs >= 3 players to be meaningful)."""
    by_pos: dict[str, list[PlayerReport]] = {}
    for r in reports:
        by_pos.setdefault(POSITION_GROUPS.get(r.position, r.position), []).append(r)
    for group in by_pos.values():
        if len(group) < 3:
            continue
        for m in REGISTRY:
            vals = [r.grades[m].score for r in group]
            for r in group:
                r.grades[m].percentile = _pct(r.grades[m].score, vals)
        comps = [r.composite for r in group]
        for r in group:
            r.composite_percentile = _pct(r.composite, comps)


def _pct(x: float, vals: list[float]) -> float:
    below = sum(v < x for v in vals) + 0.5 * (sum(v == x for v in vals) - 1)
    return 100 * below / max(1, len(vals) - 1)
