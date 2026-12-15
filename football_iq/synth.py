"""Synthetic play generator with *known* player traits.

There is no public ground truth for "football IQ", so the metric engine is
validated the way you validate any measurement instrument: simulate players
whose processing traits you control, run the metrics, and check that (a) each
metric recovers its own trait (convergent validity) and (b) it is not just
echoing the others (discriminant validity). See examples/validate.py.

The simulation is deliberately simple kinematics (steer toward an intended
point under speed/acceleration limits). It models the *decision process*:
what the player is trying to do, how late he updates, and whether he picks the
right thing. Not a physics engine.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Assignment, AssignmentKind, CommEvent, Event, MotionRule, Play

TRAITS = ("recognition", "reaction", "discipline", "awareness", "decision", "adaptability", "communication")
TRAIT_TO_METRIC = {
    "recognition": "pre_snap_recognition",
    "reaction": "reaction_time",
    "discipline": "assignment_discipline",
    "awareness": "situational_awareness",
    "decision": "decision_making",
    "adaptability": "adaptability",
    "communication": "communication",
}

FPS = 10.0
LOS = 50.0


@dataclass
class Traits:
    recognition: float = 0.5
    reaction: float = 0.5
    discipline: float = 0.5
    awareness: float = 0.5
    decision: float = 0.5
    adaptability: float = 0.5
    communication: float = 0.5

    @classmethod
    def uniform(cls, v: float) -> "Traits":
        return cls(*([v] * len(TRAITS)))


class _Mover:
    def __init__(self, pos, vmax, amax=12.0):
        self.p = np.asarray(pos, float)
        self.v = np.zeros(2)
        self.vmax, self.amax = vmax, amax

    def step(self, desired):
        d = np.asarray(desired, float) - self.p
        n = np.linalg.norm(d)
        v_des = d / n * min(self.vmax, n * 2.5) if n > 1e-6 else np.zeros(2)
        dv = v_des - self.v
        m = np.linalg.norm(dv)
        lim = self.amax / FPS
        self.v = self.v + (dv if m <= lim else dv / m * lim)
        self.p = self.p + self.v / FPS
        return self.p.copy()


def _path_point(waypoints, t, speed):
    """Position along a polyline after t seconds at constant speed."""
    left = t * speed
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        if left <= L:
            return a + (b - a) * (left / max(L, 1e-9))
        left -= L
    return np.asarray(waypoints[-1], float)


def simulate_play(play_id: str, subject: str, traits: Traits, rng: np.random.Generator,
                  coverage: str | None = None, motion: bool | None = None,
                  broken: bool | None = None) -> Play:
    tr = traits
    if subject in {"QB", "X", "Z", "H", "CB2", "S2"}:
        raise ValueError(f"subject id {subject!r} collides with a scripted player")
    coverage = coverage or rng.choice(["man", "zone"])
    motion = bool(rng.random() < 0.6) if motion is None else motion
    broken = bool(rng.random() < 0.35) if broken is None else broken

    ev = {Event.LINE_SET.value: 2, Event.SNAP.value: 29}
    if motion:
        ev[Event.MOTION_START.value], ev[Event.MOTION_END.value] = 14, 26
    snap = ev["snap"]
    if broken:
        ev[Event.BREAKDOWN.value] = snap + 13
        ev[Event.PRESSURE.value] = snap + 12
        throw = snap + 34
    else:
        throw = snap + 20
    ev[Event.PASS_FORWARD.value] = throw
    ev[Event.PASS_ARRIVED.value] = throw + 9
    T = throw + 20
    ev[Event.END.value] = T - 1
    bd = ev.get("breakdown")

    # ---------- offense (scripted) ----------
    z_start = np.array([LOS, 41.0])
    z_set = np.array([LOS, 32.0]) if motion else z_start
    off = {
        "QB": [np.array([LOS - 5, 26.65])],
        "X": [np.array([LOS, 8.0])],
        "Z": [z_start.copy()],
        "H": [np.array([LOS, 15.0])],
    }
    routes = {
        "X": [(LOS, 8), (LOS + 12, 8), (LOS + 15, 4)],
        "Z": [tuple(z_set), (LOS + 18, z_set[1] + 2)],
        "H": [(LOS, 15), (LOS + 6, 20), (LOS + 9, 33)],
    }
    speed = {"X": 7.5, "Z": 8.5, "H": 7.5}
    scramble_to = np.array([LOS - 4, 40.0])
    for f in range(1, T):
        for r in ("X", "Z", "H"):
            prev = off[r][-1]
            if f < snap:
                if motion and r == "Z" and ev["motion_start"] <= f <= ev["motion_end"]:
                    k = (f - ev["motion_start"]) / (ev["motion_end"] - ev["motion_start"])
                    off[r].append(z_start + (z_set - z_start) * k)
                else:
                    off[r].append(prev.copy())
            elif bd is not None and f >= bd:
                # scramble drill: drift toward the scramble side, stay deep
                goal = np.array([prev[0] + 0.4, prev[1] + np.sign(scramble_to[1] - prev[1]) * 0.35])
                off[r].append(goal)
            else:
                off[r].append(_path_point(routes[r], (f - snap) / FPS, speed[r] * 0.85))
        qb = off["QB"][-1]
        if f > snap and bd is not None and f >= bd:
            off["QB"].append(qb + np.clip(scramble_to - qb, -0.6, 0.6))
        elif f > snap:
            off["QB"].append(qb + np.array([-0.25, 0]) if qb[0] > LOS - 8 else qb.copy())
        else:
            off["QB"].append(qb.copy())
    off = {k: np.array(v) for k, v in off.items()}

    # ---------- the scripted teammates ----------
    comm_needed = motion
    comm_ok = (not comm_needed) or rng.random() < tr.communication
    cb2 = _Mover((LOS + 6, 8), 8.0)
    s2 = _Mover((LOS + 9, 18), 8.0)
    cb2_t, s2_t = [cb2.p.copy()], [s2.p.copy()]
    for f in range(1, T):
        cb2_t.append(cb2.step(off["X"][f] + np.array([1.0, 0.5]) if f > snap else (LOS + 6, 8)))
        if f > snap and comm_ok:
            s2_t.append(s2.step(off["H"][f] + np.array([1.0, 0])))
        else:
            s2_t.append(s2.step((LOS + 12, 12)))  # stale landmark: H runs free across

    # ---------- the subject ----------
    lag = int(round(1 + (1 - tr.reaction) * 7))           # 0.1s .. 0.8s
    if coverage == "man":
        a = Assignment(AssignmentKind.MAN, target_id="Z", radius=2.5,
                       alignment=(LOS + 7, 41.0), motion_rule=MotionRule.TRAVEL, area_radius=7.0)
    else:
        a = Assignment(AssignmentKind.ZONE, landmark=(LOS + 13, 36.0), radius=4.0,
                       alignment=(LOS + 11, 42.0), post_motion_alignment=(LOS + 11, 35.0),
                       motion_rule=MotionRule.BUMP, area_radius=8.0)
    align = np.asarray(a.alignment) + rng.normal(0, (1 - tr.recognition) * 2.5, 2)
    align_at = ev["line_set"] + int(round((1 - tr.recognition) * 9))
    aware = rng.random() < tr.awareness
    right_first_step = rng.random() < tr.recognition
    bites = rng.random() > tr.discipline
    bite_len = int(4 + 10 * (1 - tr.discipline))
    reads_ball = rng.random() < tr.decision
    adapts = rng.random() < tr.adaptability
    decoy = None
    cushion = 5.0 + 3.5 * tr.awareness                    # respects the faster Z

    me = _Mover(np.asarray(a.alignment) + rng.uniform(-2, 2, 2), 7.5)
    sub = [me.p.copy()]
    others_d = lambda f: [cb2_t[f], s2_t[f]]
    target = None

    for f in range(1, T):
        k = f - lag  # the information he is acting on
        if f < align_at:
            want = sub[0]
        elif f <= snap:
            want = align
            if motion and k >= ev["motion_start"] and aware:
                if coverage == "man":
                    want = off["Z"][k] + np.array([cushion, 0])
                else:
                    want = np.asarray(a.post_motion_alignment) + rng.normal(0, 0.2, 2)
            elif coverage == "man" and not motion:
                want = off["Z"][max(k, 0)] + np.array([cushion if aware else 5.0, 0])
        elif k <= snap:
            want = sub[-1]                                  # hasn't processed the snap yet
        elif bd is not None and k >= bd and f < throw + lag:
            if adapts:
                open_ = [r for r in ("X", "Z", "H")
                         if min(np.linalg.norm(off[r][k] - o) for o in others_d(k)) > 3.0]
                pool = open_ or ["X", "Z", "H"]
                r = min(pool, key=lambda r: np.linalg.norm(off[r][k] - sub[-1]))
                want = off[r][k] + np.array([0.5, 0])
            else:
                want = sub[-1] + me.v / FPS * 0.3              # loses his man, coasts
        elif f >= throw + lag:
            if target is None:
                target = "H" if not comm_ok else rng.choice(["X", "Z", "H"], p=[0.3, 0.45, 0.25])
                decoy = rng.choice([r for r in ("X", "Z", "H") if r != target])
            land = off[target][min(throw + 9, T - 1)]
            want = land if reads_ball else off[decoy][min(f, T - 1)]
        else:
            if not right_first_step and k < snap + 4:
                want = sub[-1] + np.array([-3.0, 0])            # wrong key: steps downhill
            elif bites and snap + 6 <= k < snap + 6 + bite_len:
                want = off["QB"][k] + np.array([2.0, 0])         # eyes in the backfield
            elif coverage == "man":
                want = off["Z"][k] + np.array([1.0, 0])
            else:
                want = np.asarray(a.landmark)
        sub.append(me.step(want))

    if target is None:
        target = "H" if not comm_ok else rng.choice(["X", "Z", "H"], p=[0.3, 0.45, 0.25])
    land = off[target][throw + 9]
    ball = np.zeros((T, 2))
    for f in range(T):
        if f < throw:
            ball[f] = off["QB"][f]
        elif f < throw + 9:
            ball[f] = off["QB"][throw] + (land - off["QB"][throw]) * (f - throw) / 9
        else:
            ball[f] = off[target][f]

    tracks = {**{k: v for k, v in off.items()}, "CB2": np.array(cb2_t), "S2": np.array(s2_t),
              subject: np.array(sub)}
    teams = {k: ("OFF" if k in off else "DEF") for k in tracks}
    positions = {"QB": "QB", "X": "WR", "Z": "WR", "H": "TE", "CB2": "CB", "S2": "S", subject: "DB"}
    comms = []
    if motion and comm_ok and rng.random() < 0.9:
        comms.append(CommEvent(ev["motion_start"] + 2 + lag, subject, "point"))
    return Play(
        play_id=play_id, fps=FPS, tracks=tracks, teams=teams, positions=positions, offense="OFF",
        events=ev, assignments={subject: a}, ball=ball, passer_id="QB", target_id=str(target),
        eligible_ids=["X", "Z", "H"], comms=comms,
        top_speed={"Z": 8.5, "X": 7.5, "H": 7.5, subject: 7.5},
        meta={"comms_tagged": True, "motion_player": "Z" if motion else None,
              "coverage": str(coverage), "traits": tr.__dict__.copy()},
    )


def simulate_player(name: str, traits: Traits, n_plays: int = 40, seed: int = 0) -> list[Play]:
    rng = np.random.default_rng(seed)
    return [simulate_play(f"{name}-{i:03d}", name, traits, rng) for i in range(n_plays)]
