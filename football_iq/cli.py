"""football-iq command line.

  football-iq demo   --out report.html                 # synthetic DB room, end to end
  football-iq eval   plays.jsonl --out report.html     # native format
  football-iq bdb    --tracking t.csv --plays p.csv --players pl.csv --annotations a.json --out r.html
  football-iq video  clip.mp4 --calibration cal.json --offense KC --snap 45 --out play.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys

from .ingest.native import load_plays, save_plays
from .report import render_html
from .scoring import evaluate_all


def _write_report(plays, ids, out, subtitle, as_json):
    reports = evaluate_all(plays, ids)
    with open(out, "w") as fh:
        fh.write(render_html(reports, subtitle=subtitle))
    print(f"wrote {out} ({len(reports)} players, {len(plays)} plays)")
    if as_json:
        data = [{"player_id": r.player_id, "position": r.position, "plays": r.plays,
                 "composite": round(r.composite, 1),
                 "grades": {m: {"score": round(g.score, 1), "n": g.n, "reliability": g.reliability,
                                "percentile": g.percentile} for m, g in r.grades.items()}}
                for r in reports]
        with open(as_json, "w") as fh:
            json.dump(data, fh, indent=2)
        print(f"wrote {as_json}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="football-iq")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="simulate a position room with known traits and report on it")
    d.add_argument("--plays", type=int, default=60)
    d.add_argument("--out", default="football_iq_demo.html")
    d.add_argument("--json")
    d.add_argument("--save-plays")

    e = sub.add_parser("eval", help="grade plays stored in football-iq JSONL")
    e.add_argument("plays")
    e.add_argument("--players", nargs="*")
    e.add_argument("--out", default="football_iq_report.html")
    e.add_argument("--json")

    b = sub.add_parser("bdb", help="grade Big Data Bowl-style tracking + assignment annotations")
    b.add_argument("--tracking", required=True, nargs="+", help="one or more tracking CSVs")
    b.add_argument("--plays", required=True)
    b.add_argument("--players-csv")
    b.add_argument("--games-csv", help="needed for 2019-2021 data where team is home/away")
    b.add_argument("--annotations", help="coach/film-room tags (JSON); omit to infer everything")
    b.add_argument("--no-infer", action="store_true", help="grade only tagged players/plays")
    b.add_argument("--absolute", action="store_true", help="absolute grades instead of peer-relative")
    b.add_argument("--groups", nargs="*", default=["DB", "LB", "DL", "QB"],
                   help="position groups to include (DB LB DL QB OL WR TE RB), or 'all'")
    b.add_argument("--min-plays", type=int, default=15)
    b.add_argument("--players", nargs="*")
    b.add_argument("--out", default="football_iq_report.html")
    b.add_argument("--json")

    t = sub.add_parser("tagger", help="export Big Data Bowl pass plays for the film-room tagger page")
    t.add_argument("--tracking", required=True, nargs="+")
    t.add_argument("--plays", required=True)
    t.add_argument("--players-csv")
    t.add_argument("--games-csv")
    t.add_argument("--title", default="")
    t.add_argument("--out", default="tagger/plays.json")

    c = sub.add_parser("tags", help="convert tags saved by the tagger page into grader annotations")
    c.add_argument("tags_json", help="JSON {play_id: tag} (the page's 'Copy tags JSON')")
    c.add_argument("--plays-json", help="the tagger's plays.json (frame offsets)")
    c.add_argument("--include-drafts", action="store_true")
    c.add_argument("--out", default="annotations.json")

    v = sub.add_parser("video", help="(experimental) All-22 clip -> field-space play JSONL")
    v.add_argument("video")
    v.add_argument("--calibration", required=True)
    v.add_argument("--offense", required=True)
    v.add_argument("--snap", type=int, help="snap frame at 10 fps; detected if omitted")
    v.add_argument("--id-map", help="JSON {tracker_id: player_id}")
    v.add_argument("--play-id", default="clip")
    v.add_argument("--out", default="play.jsonl")

    a = ap.parse_args(argv)
    if a.cmd == "demo":
        from .synth import Traits, simulate_player
        room = {"DB-Veteran": Traits(0.85, 0.75, 0.9, 0.85, 0.8, 0.7, 0.9),
                "DB-Athlete": Traits(0.4, 0.9, 0.45, 0.4, 0.55, 0.8, 0.3),
                "DB-Rookie": Traits(0.5, 0.55, 0.6, 0.35, 0.4, 0.35, 0.4),
                "DB-Starter": Traits(0.7, 0.6, 0.75, 0.7, 0.7, 0.55, 0.7),
                "DB-Backup": Traits(0.3, 0.35, 0.4, 0.3, 0.3, 0.3, 0.35)}
        plays = [p for i, (n, t) in enumerate(room.items()) for p in simulate_player(n, t, a.plays, seed=i)]
        if a.save_plays:
            save_plays(plays, a.save_plays)
        _write_report(plays, list(room), a.out,
                      f"SYNTHETIC demo: 5 simulated DBs with known traits, {a.plays} plays each", a.json)
    elif a.cmd == "eval":
        _write_report(load_plays(a.plays), a.players, a.out, a.plays, a.json)
    elif a.cmd == "bdb":
        from .ingest.bdb import load_bdb
        infer = not a.no_infer
        plays = load_bdb(list(a.tracking), a.plays, a.players_csv, a.annotations, games_csv=a.games_csv,
                         infer=infer)
        reports = evaluate_all(plays, a.players, normalize=None if a.absolute else "position")
        names, teams = {}, {}
        for p in plays:
            names.update(p.meta.get("names", {}))
            teams.update(p.teams)
        for r in reports:
            r.name, r.team = names.get(r.player_id, ""), teams.get(r.player_id, "")
        keep = [r for r in reports if r.plays >= a.min_plays
                and ("all" in a.groups or r.group in a.groups or a.players)]
        n_pass = sum("pass_forward" in p.events for p in plays)
        games = sorted({p.play_id.split("-")[0] for p in plays})
        notes = []
        n_tag = sum(bool(p.meta.get("tagged")) for p in plays)
        if n_tag:
            notes.append(f"{n_tag} of {len(plays)} plays use coach-confirmed calls from the film-room tagger; "
                         "everything else is inferred.")
        if infer:
            calls = {}
            for p in plays:
                c = p.meta.get("coverage_call", "")
                calls[c] = calls.get(c, 0) + 1
            notes.append("Assignments are INFERRED by the auto-tagger (no play calls in this data): rushers, "
                         "man vs zone and zone landmarks come from pre-snap structure. Coverage calls seen: "
                         + ", ".join(f"{k} ×{v}" for k, v in sorted(calls.items(), key=lambda kv: -kv[1])) +
                         ". Discipline and pre-snap grades are only as good as those calls; confirm on film.")
        if not a.absolute:
            notes.append("Grades are PEER-RELATIVE: each rep is scored as its percentile among reps of the same kind "
                         "by the same position group in this dataset (50 = typical). With one game, 'peers' means "
                         "the players in this game.")
        notes.append("Communication: no calls or signals are tagged in Big Data Bowl data, so this grade uses only "
                     "the uncovered-receiver / free-rusher proxy (low confidence).")
        with open(a.out, "w") as fh:
            fh.write(render_html(keep, title="Football IQ — processing report",
                                 subtitle=f"{len(games)} game(s) {', '.join(games)} · {len(plays)} plays "
                                          f"({n_pass} passes) · players with ≥{a.min_plays} plays",
                                 notes=notes,
                                 play_labels={p.play_id: p.meta.get("description", "") for p in plays}))
        print(f"wrote {a.out} ({len(keep)} players, {len(plays)} plays)")
        if a.json:
            with open(a.json, "w") as fh:
                json.dump([{"player_id": r.player_id, "name": r.name, "team": r.team, "position": r.position,
                            "plays": r.plays, "composite": round(r.composite, 1),
                            "composite_percentile": r.composite_percentile,
                            "grades": {m: {"score": round(g.score, 1), "n": g.n, "reliability": g.reliability,
                                           "percentile": g.percentile} for m, g in r.grades.items()}}
                           for r in reports], fh, indent=2)
            print(f"wrote {a.json}")
    elif a.cmd == "tagger":
        from .ingest.bdb import load_bdb
        from .tagger.build import export_plays, jerseys_from_tracking
        plays = load_bdb(list(a.tracking), a.plays, a.players_csv, games_csv=a.games_csv, infer=True)
        n = export_plays(plays, jerseys_from_tracking(list(a.tracking)), a.out, a.title)
        print(f"wrote {a.out}: {n} pass plays. Publish it beside tagger/index.html.")
    elif a.cmd == "tags":
        from .tagger.build import tags_to_annotations
        ann = tags_to_annotations(json.load(open(a.tags_json)), a.plays_json,
                                  confirmed_only=not a.include_drafts)
        with open(a.out, "w") as fh:
            json.dump(ann, fh, indent=1)
        print(f"wrote {a.out}: {len(ann)} plays. Grade with: football-iq bdb ... --annotations {a.out}")
    elif a.cmd == "video":
        from .video.all22 import detect_snap, process_video, to_play
        raw = process_video(a.video, a.calibration)
        idm = {int(k): v for k, v in json.load(open(a.id_map)).items()} if a.id_map else None
        play = to_play(raw, a.play_id, a.offense, {}, idm)
        play.events["snap"] = a.snap if a.snap is not None else detect_snap(play)
        save_plays([play], a.out)
        print(f"wrote {a.out}: {len(play.tracks)} tracks, snap at frame {play.events['snap']}. "
              "Add assignments (and other events) before running `eval`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
