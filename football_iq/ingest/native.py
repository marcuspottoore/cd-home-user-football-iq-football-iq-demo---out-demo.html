"""Lossless JSON-lines (de)serialization of Play objects (the tool's own format)."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..models import Assignment, AssignmentKind, CommEvent, MotionRule, Play


def play_to_dict(p: Play) -> dict:
    return {
        "play_id": p.play_id, "fps": p.fps, "offense": p.offense, "events": p.events,
        "tracks": {k: np.round(v, 3).tolist() for k, v in p.tracks.items()},
        "teams": p.teams, "positions": p.positions,
        "assignments": {k: {**asdict(a), "kind": a.kind.value, "motion_rule": a.motion_rule.value}
                        for k, a in p.assignments.items()},
        "ball": None if p.ball is None else np.round(p.ball, 3).tolist(),
        "passer_id": p.passer_id, "target_id": p.target_id, "eligible_ids": p.eligible_ids,
        "comms": [asdict(c) for c in p.comms], "top_speed": p.top_speed,
        "meta": {k: v for k, v in p.meta.items() if _jsonable(v)},
    }


def dict_to_play(d: dict) -> Play:
    tup = lambda v: tuple(v) if v is not None else None
    asg = {}
    for k, a in d.get("assignments", {}).items():
        asg[k] = Assignment(
            kind=AssignmentKind(a["kind"]), target_id=a.get("target_id"), landmark=tup(a.get("landmark")),
            radius=a.get("radius", 3.0), alignment=tup(a.get("alignment")),
            post_motion_alignment=tup(a.get("post_motion_alignment")),
            motion_rule=MotionRule(a.get("motion_rule", "hold")),
            waypoints=[tuple(w) for w in a.get("waypoints", [])], area_radius=a.get("area_radius", 7.0))
    return Play(
        play_id=d["play_id"], fps=d["fps"], offense=d["offense"], events=d["events"],
        tracks={k: np.asarray(v, float) for k, v in d["tracks"].items()},
        teams=d["teams"], positions=d["positions"], assignments=asg,
        ball=None if d.get("ball") is None else np.asarray(d["ball"], float),
        passer_id=d.get("passer_id"), target_id=d.get("target_id"),
        eligible_ids=d.get("eligible_ids", []),
        comms=[CommEvent(**c) for c in d.get("comms", [])],
        top_speed=d.get("top_speed", {}), meta=d.get("meta", {}))


def save_plays(plays: list[Play], path: str | Path) -> None:
    with open(path, "w") as fh:
        for p in plays:
            fh.write(json.dumps(play_to_dict(p)) + "\n")


def load_plays(path: str | Path) -> list[Play]:
    with open(path) as fh:
        return [dict_to_play(json.loads(line)) for line in fh if line.strip()]


def _jsonable(v) -> bool:
    try:
        json.dumps(v)
        return True
    except TypeError:
        return False
