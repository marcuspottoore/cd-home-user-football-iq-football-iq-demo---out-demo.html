"""Export plays for the film-room tagger page, and turn saved tags back into
the annotation JSON that ``football_iq.ingest.bdb.load_bdb`` reads.

The page (tagger/index.html) replays each pass play from tracking, pre-fills
the auto-tagger's *inferred* call as a draft, and lets a coach confirm or
correct it: coverage, each defender's job (man target / zone landmark / rush),
motion rule, pressure and breakdown frames, and communication cues.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..models import Event, Play

TAG_KINDS = ("man", "zone", "rush", "gap", "unknown")


def _flat(arr: np.ndarray) -> list[int]:
    """(T, 2) yards -> flat list of decimetres (ints keep the file small)."""
    return np.round(arr * 10).astype(int).ravel().tolist()


def play_payload(p: Play, jerseys: dict[str, int], start_pad: int = 15) -> dict:
    snap = p.ev(Event.SNAP)
    f0 = max(0, min(snap - start_pad, p.events.get("line_set", snap)))
    end = p.events.get("end", p.n_frames - 1)
    f1 = min(p.n_frames - 1, max(end, (p.ev(Event.PASS_ARRIVED) or 0) + 10))
    sl = slice(f0, f1 + 1)
    players = {}
    for pid, tr in p.tracks.items():
        players[pid] = {"n": p.name(pid), "j": jerseys.get(pid), "p": p.positions.get(pid, "?"),
                        "t": "O" if p.side(pid) == "offense" else "D", "xy": _flat(tr[sl])}
    inferred = {}
    for pid, a in p.assignments.items():
        if p.side(pid) != "defense":
            continue
        inferred[pid] = {"kind": a.kind.value if a.kind.value in TAG_KINDS else "unknown",
                         "target_id": a.target_id,
                         "landmark": [round(a.landmark[0], 1), round(a.landmark[1], 1)] if a.landmark else None,
                         "motion_rule": a.motion_rule.value}
    ev = {k: v - f0 for k, v in p.events.items() if f0 <= v <= f1}
    call = p.meta.get("coverage_call", "")
    return {
        "id": p.play_id, "desc": p.meta.get("description", ""), "off": p.offense,
        "def": next((t for t in set(p.teams.values()) if t != p.offense), ""), "f0": f0, "n": f1 - f0 + 1,
        "fps": p.fps, "events": ev, "players": players,
        "ball": _flat(p.ball[sl]) if p.ball is not None else None,
        "eligibles": p.eligibles(), "passer": p.passer_id, "target": p.target_id,
        "draft": {"man_zone": call.split(",")[0].strip() if call else "unknown",
                  "shell": call.split(",")[1].strip() if "," in call else "",
                  "assignments": inferred,
                  "events": {k: v - f0 for k, v in p.events.items()
                             if k in ("pressure", "breakdown") and f0 <= v <= f1}},
    }


def export_plays(plays: list[Play], jerseys: dict[str, int], out: str | Path, title: str) -> int:
    passes = [p for p in plays if p.ev(Event.PASS_FORWARD) is not None]
    data = {"title": title, "plays": [play_payload(p, jerseys) for p in passes]}
    Path(out).write_text(json.dumps(data, separators=(",", ":")))
    return len(passes)


def jerseys_from_tracking(paths) -> dict[str, int]:
    import pandas as pd
    out = {}
    for path in paths if isinstance(paths, (list, tuple)) else [paths]:
        df = pd.read_csv(path, usecols=lambda c: c in ("nflId", "jerseyNumber"))
        df = df.dropna().drop_duplicates("nflId")
        out.update({str(int(r.nflId)): int(r.jerseyNumber) for r in df.itertuples()})
    return out


def tags_to_annotations(tags: dict[str, dict], plays_json: str | Path | None = None,
                        confirmed_only: bool = True) -> dict:
    """Saved page tags {play_id: tag} -> load_bdb annotation JSON.

    Frames in tags are relative to the exported clip; plays.json gives each
    clip's offset (f0) so they map back to the loader's frame indices."""
    offsets = {}
    if plays_json:
        offsets = {p["id"]: p["f0"] for p in json.loads(Path(plays_json).read_text())["plays"]}
    out = {}
    for pid, t in tags.items():
        if confirmed_only and t.get("status") != "confirmed":
            continue
        f0 = offsets.get(pid, t.get("f0", 0))
        asg = {}
        for d, a in (t.get("assignments") or {}).items():
            kind = a.get("kind", "unknown")
            e = {"kind": kind, "motion_rule": a.get("motion_rule") or "unknown"}
            if kind == "man" and a.get("target_id"):
                e.update(target_id=a["target_id"], radius=2.5, area_radius=6.0)
            elif kind in ("zone", "gap") and a.get("landmark"):
                e.update(landmark=a["landmark"], radius=5.0 if kind == "zone" else 1.5, area_radius=8.0)
            elif kind in ("man", "zone", "gap"):
                e["kind"] = "unknown"       # incomplete tag: don't grade discipline against it
            asg[d] = e
        out[pid] = {
            "assignments": asg,
            "events": {k: int(v) + f0 for k, v in (t.get("events") or {}).items() if v is not None},
            "comms": [{"frame": int(c["frame"]) + f0, "player_id": c["player_id"], "kind": c.get("kind", "signal")}
                      for c in t.get("comms", [])],
            "man_zone": t.get("man_zone"), "coverage": t.get("coverage"),
            "comms_tagged": bool(t.get("comms_tagged")),
            "note": t.get("note", ""),
        }
    return out
