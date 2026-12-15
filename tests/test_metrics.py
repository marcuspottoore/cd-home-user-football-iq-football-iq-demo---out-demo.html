import numpy as np
import pytest

from football_iq.metrics import REGISTRY, adaptability, decision, discipline, pre_snap, reaction
from football_iq.models import Assignment, AssignmentKind, Play
from football_iq.scoring import evaluate_player, grade
from football_iq.synth import TRAIT_TO_METRIC, TRAITS, Traits, simulate_player


def line(start, vel, T=40, fps=10.0, start_frame=0):
    """Stand at `start` until start_frame, then move at `vel` yd/s."""
    p = np.tile(np.asarray(start, float), (T, 1))
    for f in range(start_frame, T):
        p[f] = np.asarray(start) + np.asarray(vel) * (f - start_frame) / fps
    return p


def base_play(defender_track, **kw):
    T = len(defender_track)
    tracks = {"WR": line((50, 20), (8, 0), T, start_frame=10), "QB": line((45, 26), (0, 0), T),
              "CB": defender_track}
    return Play("p1", 10.0, tracks, {"WR": "O", "QB": "O", "CB": "D"},
                {"WR": "WR", "QB": "QB", "CB": "CB"}, "O",
                events=kw.pop("events", {"line_set": 0, "snap": 10, "pass_forward": 30, "pass_arrived": 36}),
                assignments={"CB": Assignment(AssignmentKind.MAN, target_id="WR", radius=2.5,
                                              alignment=(56, 20))},
                passer_id="QB", target_id="WR", eligible_ids=["WR"], **kw)


def test_man_coverage_on_hip_is_disciplined_and_drifting_is_not():
    good = base_play(line((56, 20), (8, 0), start_frame=10))
    bad = base_play(line((56, 20), (0, 6), start_frame=10))   # runs sideline-to-sideline
    sg = discipline.evaluate(good, "CB")[0].score
    sb = discipline.evaluate(bad, "CB")[0].score
    assert sg >= 0.85 and sb < 0.4


def test_reaction_faster_onset_scores_higher():
    fast = base_play(line((56, 20), (8, 0), start_frame=11))
    slow = base_play(line((56, 20), (8, 0), start_frame=17))
    f = [o for o in reaction.evaluate(fast, "CB") if "snap" in o.detail][0]
    s = [o for o in reaction.evaluate(slow, "CB") if "snap" in o.detail][0]
    assert f.score > s.score
    assert "0.0" in f.detail or "0.1" in f.detail


def test_first_step_wrong_direction_penalised():
    right = base_play(line((56, 20), (6, 0), start_frame=10))
    wrong = base_play(line((56, 20), (-6, 0), start_frame=10))
    r = [o for o in pre_snap.evaluate(right, "CB") if "first step" in o.detail][0].score
    w = [o for o in pre_snap.evaluate(wrong, "CB") if "first step" in o.detail][0].score
    assert r > 0.9 and w == 0.0


def test_passer_decision_prefers_open_receiver():
    T = 40
    tracks = {"QB": line((45, 26), (0, 0), T), "A": line((60, 10), (0, 0), T),
              "B": line((60, 40), (0, 0), T), "D1": line((61, 10), (0, 0), T)}  # D1 blankets A
    teams = {"QB": "O", "A": "O", "B": "O", "D1": "D"}
    mk = lambda tgt: Play("p", 10.0, tracks, teams, {k: "?" for k in tracks}, "O",
                          {"snap": 5, "pass_forward": 20, "pass_arrived": 28}, passer_id="QB",
                          target_id=tgt, eligible_ids=["A", "B"])
    assert decision.evaluate(mk("B"), "QB")[0].score == pytest.approx(1.0)
    assert decision.evaluate(mk("A"), "QB")[0].score < 0.3


def test_metrics_skip_when_not_applicable():
    p = base_play(line((56, 20), (8, 0), start_frame=10))
    assert adaptability.evaluate(p, "CB") == []            # no breakdown on this play
    assert REGISTRY["communication"](p, "CB") == []         # nothing required a call


def test_shrinkage_pulls_small_samples_to_prior():
    from football_iq.models import Observation
    one = [Observation("m", "p", 1.0)]
    many = [Observation("m", f"p{i}", 1.0) for i in range(30)]
    assert 50 < grade(one, "m").score < grade(many, "m").score < 100


@pytest.mark.parametrize("trait", TRAITS)
def test_each_metric_recovers_its_trait(trait):
    lo, hi = Traits(), Traits()
    setattr(lo, trait, 0.1)
    setattr(hi, trait, 0.9)
    m = TRAIT_TO_METRIC[trait]
    rl = evaluate_player(simulate_player("LO", lo, 80, seed=7), "LO").grades[m].raw
    rh = evaluate_player(simulate_player("HI", hi, 80, seed=7), "HI").grades[m].raw
    assert rh - rl > 8, f"{m}: {rl:.1f} -> {rh:.1f}"


def test_composite_ranks_uniform_players():
    comps = [evaluate_player(simulate_player("P", Traits.uniform(t), 60, seed=1), "P").composite
             for t in (0.2, 0.5, 0.8)]
    assert comps == sorted(comps)
