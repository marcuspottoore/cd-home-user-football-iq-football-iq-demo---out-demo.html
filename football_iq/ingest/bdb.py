"""Load NFL Big Data Bowl tracking data (every edition's schema, 2019 -> today).

Handles the column differences between editions:
  frame id     ``frameId`` | ``frame.id``
  team         ``club`` (abbr) | ``team`` ("home"/"away"/"football"/"ball")
  position     tracking ``position`` | players ``position`` | players ``PositionAbbr``
  direction    ``playDirection`` | inferred from where the offense lines up

Assignments are not in Big Data Bowl data. Supply them as JSON (the coaches'
call / film-room tags, format below) or pass ``infer=True`` to let
``football_iq.ingest.infer`` derive them from pre-snap structure (flagged as
inferred in the report).

{
  "2022091200-64": {
    "assignments": {
      "47857": {"kind": "man", "target_id": "52536", "alignment": [57, 41],
                "motion_rule": "travel", "radius": 2.5},
      "43294": {"kind": "zone", "landmark": [63, 36], "radius": 4, "alignment": [61, 42],
                "post_motion_alignment": [61, 35], "motion_rule": "bump"}
    },
    "events": {"breakdown": 41, "pressure": 39},      # frame indices (0-based)
    "target_id": "52536", "passer_id": "38577",
    "comms": [{"frame": 18, "player_id": "43294", "kind": "point"}],
    "ball_carrier": null
  }
}

Coordinates are normalized so the offense always moves toward +x.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..models import Assignment, AssignmentKind, CommEvent, Event, MotionRule, Play

EVENT_MAP = {
    "line_set": Event.LINE_SET, "man_in_motion": Event.MOTION_START, "ball_snap": Event.SNAP,
    "snap_direct": Event.SNAP, "autoevent_ballsnap": Event.SNAP, "handoff": Event.HANDOFF,
    "pass_forward": Event.PASS_FORWARD, "autoevent_passforward": Event.PASS_FORWARD,
    "pass_shovel": Event.PASS_FORWARD,
    "pass_arrived": Event.PASS_ARRIVED, "qb_sack": Event.END, "tackle": Event.END,
    "out_of_bounds": Event.END, "touchdown": Event.END, "pass_outcome_incomplete": Event.END,
    "qb_strip_sack": Event.END, "run": Event.HANDOFF,
}
FIELD_W = 160 / 3
ELIGIBLE = {"WR", "TE", "RB", "FB", "HB"}


def load_annotations(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def parse_assignment(d: dict) -> Assignment:
    tup = lambda v: tuple(v) if v is not None else None
    return Assignment(
        kind=AssignmentKind(d["kind"]),
        target_id=str(d["target_id"]) if d.get("target_id") is not None else None,
        landmark=tup(d.get("landmark")), radius=float(d.get("radius", 3.0)),
        alignment=tup(d.get("alignment")), post_motion_alignment=tup(d.get("post_motion_alignment")),
        motion_rule=MotionRule(d.get("motion_rule", "hold")),
        waypoints=[tuple(w) for w in d.get("waypoints", [])],
        area_radius=float(d.get("area_radius", 7.0)),
    )


def _normalize(trk, players, games):
    import pandas as pd
    trk = trk.rename(columns={"frame.id": "frameId"})
    if "club" not in trk.columns:
        trk["club"] = trk["team"].astype(str)
    trk["club"] = trk["club"].astype(str)
    ball = trk["nflId"].isna()
    if "displayName" in trk.columns:
        ball |= trk["displayName"].astype(str).str.lower().eq("football")
    trk["is_ball"] = ball
    # "home"/"away" -> team abbreviations, via games.csv
    if games is not None and trk["club"].isin(["home", "away"]).any():
        g = games.set_index("gameId")
        home = trk["gameId"].map(g["homeTeamAbbr"])
        away = trk["gameId"].map(g["visitorTeamAbbr"])
        trk.loc[trk["club"] == "home", "club"] = home[trk["club"] == "home"]
        trk.loc[trk["club"] == "away", "club"] = away[trk["club"] == "away"]
    pos_map = {}
    if players is not None:
        col = "position" if "position" in players.columns else "PositionAbbr"
        pos_map = dict(zip(players["nflId"].astype("Int64").astype(str), players[col]))
    if "position" in trk.columns:
        for nid, pos in trk.loc[~ball, ["nflId", "position"]].drop_duplicates("nflId").itertuples(index=False):
            pos_map.setdefault(str(int(nid)), pos)
    return trk, pos_map


def load_bdb(tracking_csv: str | Path | list, plays_csv: str | Path, players_csv: str | Path | None = None,
             annotations: dict | str | Path | None = None, games_csv: str | Path | None = None,
             fps: float = 10.0, only_annotated: bool = True, infer: bool = False,
             include_special_teams: bool = False) -> list[Play]:
    import pandas as pd  # optional dependency

    paths = tracking_csv if isinstance(tracking_csv, list) else [tracking_csv]
    trk = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    plays = pd.read_csv(plays_csv)
    players = pd.read_csv(players_csv) if players_csv else None
    games = pd.read_csv(games_csv) if games_csv else None
    trk, pos_map = _normalize(trk, players, games)
    ann = load_annotations(annotations) if isinstance(annotations, (str, Path)) else (annotations or {})
    info = {(r["gameId"], r["playId"]): r for r in plays.to_dict("records")}
    speed = trk[~trk["is_ball"]].groupby("nflId")["s"].quantile(0.995).to_dict() if "s" in trk else {}

    out = []
    for (g, p), df in trk.groupby(["gameId", "playId"], sort=False):
        key = f"{g}-{p}"
        meta_row = info.get((g, p), {})
        if not include_special_teams and _is_st(meta_row):
            continue
        if only_annotated and ann and not infer and key not in ann:
            continue
        a = ann.get(key, {})
        frames = np.sort(df["frameId"].unique())
        f0, T = int(frames[0]), int(frames[-1] - frames[0] + 1)

        events = {}
        for r in df.drop_duplicates("frameId")[["frameId", "event"]].dropna().itertuples():
            e = EVENT_MAP.get(str(r.event))
            if e is not None and e.value not in events:
                events[e.value] = int(r.frameId) - f0
        if Event.SNAP.value not in events:
            continue
        offense = str(meta_row.get("possessionTeam", ""))

        players_df = df[~df["is_ball"]]
        flip = _flip(df, players_df, offense, events[Event.SNAP.value] + f0)
        tracks, teams, positions, names = {}, {}, {}, {}
        for nid, pdf in players_df.groupby("nflId"):
            pid = str(int(nid))
            if "displayName" in pdf.columns:
                names[pid] = str(pdf["displayName"].iloc[0])
            tracks[pid] = _to_array(pdf, f0, T, flip)
            teams[pid] = str(pdf["club"].iloc[0])
            positions[pid] = str(pos_map.get(pid, "?"))
        ball = _to_array(df[df["is_ball"]], f0, T, flip) if df["is_ball"].any() else None

        events.update({k: int(v) for k, v in a.get("events", {}).items()})
        if Event.MOTION_START.value in events and Event.MOTION_END.value not in events:
            events[Event.MOTION_END.value] = events[Event.SNAP.value]

        play = Play(
            play_id=key, fps=fps, tracks=tracks, teams=teams, positions=positions,
            offense=offense, events=events,
            assignments={str(k): parse_assignment(v) for k, v in a.get("assignments", {}).items()},
            ball=ball, passer_id=_s(a.get("passer_id")), target_id=_s(a.get("target_id")),
            eligible_ids=[pid for pid in tracks if teams[pid] == offense and positions[pid] in ELIGIBLE],
            comms=[CommEvent(int(c["frame"]), str(c["player_id"]), c.get("kind", "signal"))
                   for c in a.get("comms", [])],
            top_speed={pid: float(speed[int(pid)]) for pid in tracks if int(pid) in speed},
            meta={"comms_tagged": bool(a.get("comms_tagged", bool(a.get("comms")))), "names": names, "ball_carrier": _s(a.get("ball_carrier")),
                  "description": str(meta_row.get("playDescription", "")),
                  "pass_result": str(meta_row.get("PassResult", meta_row.get("passResult", ""))),
                  "charted_man_zone": _clean(a.get("man_zone")) or _clean(meta_row.get("pff_manZone")),
                  "charted_coverage": _clean(a.get("coverage")) or _clean(meta_row.get("pff_passCoverage")),
                  "tagged": bool(a.get("assignments"))},
        )
        if infer:
            from .infer import infer_play
            infer_play(play, keep_existing=True)
        if play.assignments:
            out.append(play)
    return out


def _is_st(row) -> bool:
    if not row:
        return False
    if str(row.get("isSTPlay", "")).upper() == "TRUE":
        return True
    return str(row.get("specialTeamsPlayType", "nan")) not in ("nan", "None", "")


def _flip(df, players_df, offense, snap_frame) -> bool:
    if "playDirection" in df.columns:
        return str(df["playDirection"].iloc[0]) == "left"
    at = players_df[players_df["frameId"] == snap_frame]
    if at.empty or not offense:
        return False
    ox = at.loc[at["club"] == offense, "x"].mean()
    dx = at.loc[at["club"] != offense, "x"].mean()
    return bool(ox > dx)          # offense on the high-x side => moving left


def _clean(v):
    return "" if v is None or str(v) in ("nan", "NA", "None") else str(v)


def _s(v):
    return None if v is None else str(v)


def _to_array(pdf, f0: int, T: int, flip: bool) -> np.ndarray:
    arr = np.full((T, 2), np.nan)
    idx = pdf["frameId"].to_numpy().astype(int) - f0
    arr[idx, 0], arr[idx, 1] = pdf["x"].to_numpy(), pdf["y"].to_numpy()
    if flip:
        arr[:, 0], arr[:, 1] = 120 - arr[:, 0], FIELD_W - arr[:, 1]
    for c in range(2):
        col = arr[:, c]
        good = ~np.isnan(col)
        if good.any():
            arr[:, c] = np.interp(np.arange(T), np.flatnonzero(good), col[good])
    return arr
