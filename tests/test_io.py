import json

import numpy as np
import pandas as pd

from football_iq.cli import main
from football_iq.ingest.bdb import load_bdb
from football_iq.ingest.native import load_plays, save_plays
from football_iq.scoring import evaluate_player
from football_iq.synth import Traits, simulate_player


def test_native_roundtrip(tmp_path):
    plays = simulate_player("D", Traits(), 5, seed=2)
    save_plays(plays, tmp_path / "p.jsonl")
    back = load_plays(tmp_path / "p.jsonl")
    a = evaluate_player(plays, "D").composite
    b = evaluate_player(back, "D").composite
    assert abs(a - b) < 0.5


def test_bdb_loader_flips_left_plays_and_maps_events(tmp_path):
    rows = []
    for f in range(1, 31):
        ev = {5: "line_set", 10: "ball_snap", 25: "pass_forward"}.get(f)
        rows.append(dict(gameId=1, playId=7, nflId=100, frameId=f, club="KC", playDirection="left",
                         x=70 - 0.5 * max(0, f - 10), y=20.0, event=ev, displayName="WR A"))
        rows.append(dict(gameId=1, playId=7, nflId=200, frameId=f, club="BUF", playDirection="left",
                         x=64 - 0.5 * max(0, f - 11), y=20.0, event=ev, displayName="CB B"))
        rows.append(dict(gameId=1, playId=7, nflId=np.nan, frameId=f, club="football", playDirection="left",
                         x=72.0, y=26.0, event=ev, displayName="football"))
    pd.DataFrame(rows).to_csv(tmp_path / "t.csv", index=False)
    pd.DataFrame([dict(gameId=1, playId=7, possessionTeam="KC")]).to_csv(tmp_path / "p.csv", index=False)
    ann = {"1-7": {"assignments": {"200": {"kind": "man", "target_id": "100", "alignment": [56, 33.3]}},
                   "target_id": "100"}}
    (tmp_path / "a.json").write_text(json.dumps(ann))
    plays = load_bdb(tmp_path / "t.csv", tmp_path / "p.csv", annotations=tmp_path / "a.json")
    p = plays[0]
    assert p.events["snap"] == 9 and p.events["pass_forward"] == 24
    assert p.tracks["100"][0][0] == 50 and p.tracks["200"][-1][0] > p.tracks["200"][0][0]  # moving +x
    assert p.side("200") == "defense"
    r = evaluate_player(plays, "200")
    assert r.grades["assignment_discipline"].n == 1


def test_cli_demo(tmp_path):
    out = tmp_path / "r.html"
    assert main(["demo", "--plays", "8", "--out", str(out), "--json", str(tmp_path / "r.json")]) == 0
    assert "<svg" in out.read_text()
    assert len(json.loads((tmp_path / "r.json").read_text())) == 5


def _bdb_2017_style(tmp_path, d_x_after=None):
    """Two-receiver pass play in the 2017 schema: frame.id, team=home/away/ball, no playDirection."""
    rows = []
    T = 50
    for f in range(1, T + 1):
        ev = {3: "line_set", 10: "ball_snap", 35: "pass_forward", 44: "pass_arrived"}.get(f)
        t = max(0, f - 10) / 10
        def add(nid, name, team, x, y):
            rows.append({"time": "", "x": x, "y": y, "s": 5.0, "dis": 0.5, "dir": 0, "event": ev,
                         "nflId": nid, "displayName": name, "jerseyNumber": 1, "team": team,
                         "frame.id": f, "gameId": 9, "playId": 3})
        # offense (home, NE) lines up at high x and moves toward low x (i.e. "left")
        add(1, "Tom Brady", "home", 75 + min(t, 1.0) * 2, 26.6)
        brk = max(0.0, t - 1.5) * 5                         # in-breaking route after 1.5s
        add(2, "Wide Open", "home", 70 - 7 * min(t, 1.5) - 2 * max(0, t - 1.5), 10 + brk)
        add(3, "Well Covered", "home", 70 - 7 * min(t, 1.5) - 2 * max(0, t - 1.5), 40 - brk)
        add(4, "Big Guard", "home", 70.5, 25)
        # off-man corners: 5 yd cushion that closes, and they follow the break
        add(5, "Corner One", "away", 65 - 6 * min(t, 1.5) - 2 * max(0, t - 1.5), 11 + brk)
        add(6, "Corner Two", "away", 65 - 6 * min(t, 1.5) - 2 * max(0, t - 1.5), 40.5 - brk)
        add(7, "Rusher", "away", 69, 24 + t)
        add(None, "football", "ball", 70, 26.6)
    df = pd.DataFrame(rows)
    df.loc[df.displayName == "football", "nflId"] = np.nan
    df.to_csv(tmp_path / "t.csv", index=False)
    pd.DataFrame([dict(gameId=9, playId=3, possessionTeam="NE", isSTPlay=False,
                       playDescription="(Shotgun) T.Brady pass short left to W.Open for 7 yards")]
                 ).to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame([dict(nflId=i, PositionAbbr=pos) for i, pos in
                  [(1, "QB"), (2, "WR"), (3, "WR"), (4, "G"), (5, "CB"), (6, "CB"), (7, "DE")]]
                 ).to_csv(tmp_path / "pl.csv", index=False)
    pd.DataFrame([dict(gameId=9, homeTeamAbbr="NE", visitorTeamAbbr="KC")]).to_csv(tmp_path / "g.csv", index=False)


def test_2017_schema_with_inferred_assignments(tmp_path):
    _bdb_2017_style(tmp_path)
    plays = load_bdb(tmp_path / "t.csv", tmp_path / "p.csv", tmp_path / "pl.csv",
                     games_csv=tmp_path / "g.csv", infer=True)
    p = plays[0]
    assert p.offense == "NE" and p.teams["5"] == "KC"
    assert p.tracks["2"][-1][0] > p.tracks["2"][0][0]          # normalized: offense moves +x
    assert p.passer_id == "1" and p.target_id == "2"             # target from play-by-play text
    a = p.assignments
    assert a["7"].kind.value == "rush"
    assert a["5"].kind.value == "man" and a["5"].target_id == "2"
    assert a["6"].kind.value == "man" and a["6"].target_id == "3"
    assert all(x.inferred for x in a.values())
    assert "man" in p.meta["coverage_call"]


def test_peer_normalization_needs_enough_players():
    from football_iq.scoring import evaluate_all
    plays = simulate_player("D", Traits(), 30, seed=4)
    a = evaluate_all(plays, ["D"])[0].grades["reaction_time"].raw
    b = evaluate_all(plays, ["D"], normalize="position")[0].grades["reaction_time"].raw
    assert a == b          # one player is not a peer group: scores stay absolute


def test_tagger_roundtrip(tmp_path):
    """Export -> a coach's tag -> annotations -> loader uses the tagged call, not the inferred one."""
    from football_iq.tagger.build import export_plays, tags_to_annotations
    _bdb_2017_style(tmp_path)
    args = (tmp_path / "t.csv", tmp_path / "p.csv", tmp_path / "pl.csv")
    plays = load_bdb(*args, games_csv=tmp_path / "g.csv", infer=True)
    assert export_plays(plays, {"5": 24}, tmp_path / "plays.json", "t") == 1
    exported = json.loads((tmp_path / "plays.json").read_text())["plays"][0]
    assert exported["draft"]["assignments"]["5"]["kind"] == "man"
    f0 = exported["f0"]
    tag = {"9-3": {"status": "confirmed", "f0": f0, "coverage": "Cover 3", "man_zone": "zone",
                   "events": {"pressure": 20 - f0},
                   "assignments": {"5": {"kind": "zone", "landmark": [80, 43], "motion_rule": "unknown"},
                                   "6": {"kind": "man", "target_id": None}},   # incomplete
                   "comms": [], "comms_tagged": True}}
    ann = tags_to_annotations(tag, tmp_path / "plays.json")
    assert ann["9-3"]["events"]["pressure"] == 20
    assert ann["9-3"]["assignments"]["6"]["kind"] == "unknown"
    assert tags_to_annotations({"9-3": {**tag["9-3"], "status": "edited"}}) == {}
    (tmp_path / "a.json").write_text(json.dumps(ann))
    p = load_bdb(*args, games_csv=tmp_path / "g.csv", annotations=tmp_path / "a.json", infer=True)[0]
    assert p.assignments["5"].kind.value == "zone" and not p.assignments["5"].inferred
    assert p.assignments["7"].inferred                       # untagged player still inferred
    assert p.meta["coverage_call"].startswith("zone") and "charted" in p.meta["coverage_call"]
    assert p.events["pressure"] == 20 and p.meta["comms_tagged"]
