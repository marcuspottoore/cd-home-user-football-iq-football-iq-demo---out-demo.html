"""Core data model.

Everything downstream of the video front end works on *field-space tracking*:
per-frame (x, y) positions in yards for all 22 players plus the ball, the play's
key events, and the coached assignment for each player. That separation is
deliberate: the hard computer-vision problem (All-22 -> coordinates) is isolated
in ``football_iq.video`` and can be swapped for a commercial tracking feed
(NGS, Big Data Bowl, SkillCorner, etc.) without touching the evaluation logic.

Coordinates: x runs along the field (0-120 incl. end zones), y across (0-53.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

Point = tuple[float, float]


class AssignmentKind(str, Enum):
    MAN = "man"          # cover a specific opponent
    ZONE = "zone"        # occupy / defend a landmark
    GAP = "gap"          # fit a run gap (landmark with tight radius)
    ROUTE = "route"      # run a route through ordered waypoints
    BLOCK = "block"      # block a specific opponent
    RUSH = "rush"        # get to the passer
    PASSER = "passer"    # quarterback on a pass play
    UNKNOWN = "unknown"  # on the field, role not known (e.g. run fits without the call)


class MotionRule(str, Enum):
    TRAVEL = "travel"    # go with the motion man (man coverage)
    BUMP = "bump"        # shift to a new alignment (zone rotation)
    HOLD = "hold"        # don't react, stay put
    UNKNOWN = "unknown"  # call not known (e.g. inferred zone): don't grade motion response


class Event(str, Enum):
    LINE_SET = "line_set"
    MOTION_START = "motion_start"
    MOTION_END = "motion_end"
    SNAP = "snap"
    HANDOFF = "handoff"
    PRESSURE = "pressure"        # passer under duress
    BREAKDOWN = "breakdown"      # scramble / broken play / busted protection
    PASS_FORWARD = "pass_forward"
    PASS_ARRIVED = "pass_arrived"
    END = "end"


@dataclass
class Assignment:
    """What the player was *supposed* to do on this play (from the playbook,
    the call sheet, or a film-room tag)."""
    kind: AssignmentKind
    target_id: Optional[str] = None            # man / block target
    landmark: Optional[Point] = None           # zone / gap landmark
    radius: float = 3.0                        # tolerance in yards
    alignment: Optional[Point] = None          # expected pre-snap spot
    post_motion_alignment: Optional[Point] = None
    motion_rule: MotionRule = MotionRule.HOLD
    waypoints: list[Point] = field(default_factory=list)   # routes
    area_radius: float = 7.0                   # area he's accountable for (comms / busts)
    inferred: bool = False                     # produced by the auto-tagger, not a coach


@dataclass
class CommEvent:
    """A tagged communication cue: point, signal, call, check. From a film-room
    tagger or a pose model; tracking alone can't see it."""
    frame: int
    player_id: str
    kind: str = "signal"


@dataclass
class Play:
    play_id: str
    fps: float
    tracks: dict[str, np.ndarray]              # player_id -> (T, 2) array
    teams: dict[str, str]                      # player_id -> team code
    positions: dict[str, str]                  # player_id -> position abbrev
    offense: str
    events: dict[str, int]                     # Event value -> frame index
    assignments: dict[str, Assignment] = field(default_factory=dict)
    ball: Optional[np.ndarray] = None          # (T, 2)
    passer_id: Optional[str] = None
    target_id: Optional[str] = None            # intended receiver
    eligible_ids: list[str] = field(default_factory=list)
    comms: list[CommEvent] = field(default_factory=list)
    top_speed: dict[str, float] = field(default_factory=dict)  # yd/s, optional
    meta: dict = field(default_factory=dict)

    # ---- convenience -------------------------------------------------------
    @property
    def n_frames(self) -> int:
        return next(iter(self.tracks.values())).shape[0]

    def ev(self, name: str | Event) -> Optional[int]:
        key = name.value if isinstance(name, Event) else name
        return self.events.get(key)

    def side(self, pid: str) -> str:
        return "offense" if self.teams[pid] == self.offense else "defense"

    def teammates(self, pid: str) -> list[str]:
        return [p for p, t in self.teams.items() if t == self.teams[pid] and p != pid]

    def opponents(self, pid: str) -> list[str]:
        return [p for p, t in self.teams.items() if t != self.teams[pid]]

    def eligibles(self) -> list[str]:
        if self.eligible_ids:
            return list(self.eligible_ids)
        return [p for p in self.tracks
                if self.side(p) == "offense" and self.positions.get(p) in {"WR", "TE", "RB", "FB"}]

    def name(self, pid: Optional[str]) -> str:
        """Display name if known (Big Data Bowl), else the id."""
        if pid is None:
            return "?"
        return self.meta.get("names", {}).get(pid, pid)

    def velocity(self, pid: str) -> np.ndarray:
        pos = self.tracks[pid]
        v = np.gradient(pos, axis=0) * self.fps
        return v

    def ball_landing(self) -> Optional[Point]:
        f = self.ev(Event.PASS_ARRIVED)
        if f is not None and self.ball is not None:
            return tuple(self.ball[f])
        if f is not None and self.target_id:
            return tuple(self.tracks[self.target_id][f])
        return None


@dataclass
class Observation:
    """One graded opportunity for one metric on one play."""
    metric: str
    play_id: str
    score: float            # 0..1
    weight: float = 1.0
    detail: str = ""
    confidence: float = 1.0  # 0..1, how much the measurement can be trusted
    context: str = ""        # which kind of rep (e.g. "snap", "throw") -- peers are compared within it
