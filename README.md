# football-iq

Grades how well a player **processes** football: how he reads the picture, how fast he
reacts, whether he does his job, and what he does when the play breaks. It works from
All-22 film turned into player tracking, plus the play call.

```
All-22 clip ──► video/all22.py ──► field-space tracks ─┐
NGS / Big Data Bowl CSV ──► ingest/bdb.py ─────────────┼─► 7 metrics ─► shrunk grades ─► HTML / JSON report
Playbook / film-room tags (assignments, comms) ────────┘
```

## The seven metrics

Each metric grades individual **opportunities** (reps where it applies) on a 0–1 scale.
Every rep keeps a plain-English line of evidence, so the report can point to the film to pull.

| Metric | What is measured from tracking | Graded when |
|---|---|---|
| **Pre-snap recognition** | Distance from the called alignment before motion, time to settle after the line sets, and the first-step direction in the first 0.5 s against the correct path. In man coverage the right first step mirrors the receiver's release. | He has an alignment in the call |
| **Reaction time** | Seconds from the snap to his first purposeful movement. Seconds from the throw or handoff to accelerating toward the ball. Going the wrong way counts against decision-making, not here. | Snap; throw within 15 yd; handoff |
| **Assignment discipline** | Share of frames he is on his man, landmark, gap or route between the snap and the throw, breakdown or handoff. Full credit for working back to the job: losing a step to a faster man is athleticism, drifting off him is not. Off-man cushion is allowed. | Every rep with an assignment |
| **Situational awareness** | Response to motion as the call requires: travel with the motion man, bump to the new spot, or hold. Against a faster man-coverage target, whether he plays enough cushion. | Motion or shift; speed mismatch |
| **Decision-making** | **Passer:** the chosen target's openness against the best option. **Defender:** where he is heading 0.8 s after the throw or handoff, toward the ball or a decoy. Decisions made after a pressure event count 1.5×. | Throw, handoff |
| **Adaptability** | After a breakdown (scramble, broken play), a defender is scored on closing on or plastering uncovered receivers, or chasing the passer if he was rushing. A receiver is scored on how much separation he gains. | Breakdown tagged |
| **Communication** | Was a signal or call tagged when motion, a shift or a check required one? Was there a bust in his area while he was doing his own job? Without tags only the bust proxy is available, and confidence drops to 0.4. | Motion, shift or check |

**Grading.** Each grade is a weighted mean of its reps, shrunk toward 50 (Bayesian, k=3).
That stops a player who saw motion twice from grading out at 100. Every grade comes with a
95% interval, a rep count and a reliability label. The composite weights each metric by
its importance and by how much evidence backs it. With three or more players at a
position, each grade also gets a percentile within the position group.

## Quick start

```bash
pip install -e ".[bdb,dev]"
```

```bash
football-iq demo --out demo.html --json demo.json
```

```bash
football-iq bdb --tracking tracking_week_1.csv --plays plays.csv --players-csv players.csv --annotations my_tags.json --out week1.html
```

```bash
python examples/validate.py 150
```

```bash
pytest
```

### Big Data Bowl data

The NFL's official repo (github.com/nfl-football-ops/Big-Data-Bowl) has full 10 Hz tracking for
one 2017 game (KC at NE, Sept 7 2017). It also has plays, players and games for the season:

```bash
git clone --depth 1 https://github.com/nfl-football-ops/Big-Data-Bowl bdb
```

```bash
football-iq bdb --tracking bdb/Data/tracking_gameId_2017090700.csv --plays bdb/Data/plays.csv --players-csv bdb/Data/players.csv --games-csv bdb/Data/games.csv --out report.html --json grades.json
```

The output of that run is in `examples/bdb_2017_kc_ne/`. Later editions (2021–2025, on Kaggle)
load the same way, and `--tracking` accepts several weekly files. The loader handles every
edition's column names and normalizes play direction. Special-teams plays are skipped.
Options:

* `--annotations tags.json`: use coach or film-room tags (the real call). Tagged players keep
  their tags; the rest are inferred.
* `--no-infer`: grade only tagged players.
* `--absolute`: absolute grades instead of peer-relative ones.
* `--groups DB LB DL QB` (default), or `all`.

**Auto-tagger (`ingest/infer.py`).** Big Data Bowl has no play calls, so the tool
reconstructs them:

* **Passer, target and ball carrier.** These come from the ball. On the 2017 data the ball
  track often disagrees with the play-by-play, so the target comes from the play-by-play
  text and the ball's flight is rebuilt.
* **Pressure and scramble events.**
* **Rushers.**
* **Man vs zone.** This is a team vote on whether underneath defenders stay attached through
  the route breaks. On throws under 2 s it returns **unknown** instead of guessing, because
  zone and man look the same before the breaks. When the data has PFF's charted
  `pff_manZone` / `pff_passCoverage` columns (2025 edition), those are used instead.
* **Zone landmarks.** These come from a Cover-2 or Cover-3 template chosen by the number of
  deep safeties, and are squeezed in the red zone.
* **Run plays.** Only metrics that don't depend on the call are graded, and only for
  defenders in the box.

On the 2017 game the vote called 43 passes man, 12 zone and 17 unknown. There are no labels
in that data to check those calls against.

**Peer-relative grades.** For real data, each rep is scored as its percentile among reps of
the same kind by the same position group. DBs read before they move, so their median time
to first movement after the snap is 0.6 s against 0.4 s for OL. On an absolute scale every
DB would look slow. A peer pool needs at least 6 players, so two QBs stay on the absolute
scale.

**What one game can tell you.** Not much. Most grades sit within ±8 of 50 because each
player has 15–75 reps, and the shrinkage is doing its job. Read the "film to pull" lists
(the worst reps, with the play-by-play line) rather than the composite.

### Tagging the real calls (film-room tagger)

The grades are only as good as the calls behind them. `tagger/index.html` is a page that
replays each pass play on a top-down field from the tracking data. It pre-fills the
auto-tagger's guess as a draft. A coach then scrubs the play and confirms or corrects:

* the coverage
* each defender's job: man and on whom, zone and where (click the field), rush, gap
* the motion rule
* the pressure and breakdown frames
* communication signals

```bash
football-iq tagger --tracking bdb/Data/tracking_gameId_2017090700.csv --plays bdb/Data/plays.csv --players-csv bdb/Data/players.csv --games-csv bdb/Data/games.csv --title "KC at NE · Sept 7, 2017" --out tagger/plays.json
```

Serve `tagger/` (or publish it as a Claude artifact, where tags save to the artifact's
database). Then convert the saved tags. Only confirmed plays count:

```bash
football-iq tags tags.json --plays-json tagger/plays.json --out annotations.json
```

```bash
football-iq bdb ... --annotations annotations.json
```

Tagged players are graded against the coach's call. Untagged players on the same play are
still inferred, and the report says how many plays were confirmed.

`examples/annotations_example.json` shows the tag format: assignments, plus events that
tracking can't produce (`breakdown`, `pressure`), passer, target and communication cues.

## How we know the metrics measure the right thing

No public "football IQ" ground truth exists. `football_iq/synth.py` simulates DBs whose
seven processing traits are set by hand. The simulation decides what the player is
trying to do, how late he updates, and whether he picks the right thing. The metrics are
then run blind on the result. `examples/validation_output.txt` holds the current results:

* **Convergent validity.** All seven metrics rise with the trait level. Spearman ρ is 1.0
  for six of them and 0.9 for decision-making.
* **Discriminant validity.** When one trait varies, its own metric moves by +16 to +50
  points. Off-diagonal effects mostly stay within about ±7. The larger ones are causal
  rather than leakage, and a scout would expect them. A slow processor is also late
  traveling with motion and breaking on the ball. An undisciplined defender who bit on
  the QB is out of position when the scramble starts.

Two weak spots show up. Discipline's own effect (+16) is about as large as its knock-on
effect on adaptability (+20). Pre-snap recognition also leaks into discipline (+13).

The simulation is a test harness for the code, not evidence that the grades predict NFL
success. That needs real film graded by coaches. Compare the grades with staff grades and
look at inter-rater agreement and year-over-year stability before using them in personnel
decisions.

## Limits

* **Assignments are inputs.** The software can't know the call. It grades against the
  call you give it. With no assignment, most metrics skip the player instead of guessing.
* **Communication can't be heard on tracking.** Tag the calls (film room or a pose model),
  or treat this metric as low-confidence.
* **The video front end is experimental and untested.** `football_iq/video/all22.py`
  covers YOLO + ByteTrack detection, chaining the camera homography from calibrated
  keyframes with ORB matches on the turf, and splitting teams by jersey colour. It has not
  been run on real All-22 footage, because the build environment had no OpenCV, model
  weights or film. Tracker IDs still have to be mapped to roster IDs, and players in
  pile-ups swap IDs. Use provider tracking where you have it.
* **Coverage is DB-heavy so far.** The metric plumbing handles routes, blocks, rushes and
  passers, but the thresholds were tuned on coverage players. Before grading
  OL/DL/LB/QB, retune the radii and windows on film you have graded yourself.

## Layout

```
football_iq/
  models.py          Play, Assignment, Event, Observation
  metrics/           one module per metric + shared kinematics (_util.py)
  scoring.py         shrinkage, intervals, composite, percentiles
  report.py          self-contained HTML report (light/dark, tooltips, table view)
  synth.py           trait-controlled simulator used for validation
  ingest/bdb.py      Big Data Bowl loader (all editions' schemas)
  ingest/infer.py    auto-tagger: roles, coverage call, landmarks, events
  ingest/native.py   football-iq JSONL format
  video/all22.py     experimental All-22 -> tracks front end
  tagger/build.py    export plays for the tagger page; tags -> annotations
  cli.py             demo | eval | bdb | tagger | tags | video
tagger/              film-room tagger page (index.html + plays.json for the 2017 game)
```
