"""All-22 footage -> field-space tracks (EXPERIMENTAL front end).

Pipeline
--------
1. Detect + track people per frame        (Ultralytics YOLO + ByteTrack)
2. Map image -> field coordinates          (homography from a calibrated
   keyframe, chained frame-to-frame with ORB feature matching on the turf so
   the All-22 camera's pan/zoom is followed)
3. Split players into two teams            (k-means on torso jersey colour)
4. Resample to the tracking rate, fill short gaps, emit a ``Play``

What this does NOT do (and why the rest of the tool runs on tracking data):
* Identify *who* each track is. You map tracker IDs to roster IDs yourself
  (``id_map``) or use a jersey-number OCR model. Without that, cross-play grades
  can't be attached to a player.
* Know the call. Assignments always come from the playbook / coaches' tags.
* Reliably survive pile-ups: occlusion swaps IDs in the trenches. Grade OL/DL
  from this front end with care; skill positions in space track well.

Status: written against the OpenCV / Ultralytics APIs but NOT exercised in the
environment this package was built in (no GPU, model weights, or footage).
Expect to tune thresholds on your own film before trusting the numbers. If you
have NGS / Big Data Bowl / provider tracking, use ``football_iq.ingest`` instead.

Calibration file (JSON), at least one keyframe with >= 4 point pairs:
    {"keyframes": {"0": {"image": [[x,y],...], "field": [[X,Y],...]}}}
Field points are yards (X along the field, Y across). Yard-line / hash
intersections are the easiest to click.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..models import Play


@dataclass
class VideoConfig:
    model: str = "yolov8x.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.3
    out_fps: float = 10.0
    max_gap_s: float = 1.0          # interpolate occlusions shorter than this
    min_track_s: float = 1.0        # drop tracker fragments shorter than this
    orb_features: int = 3000


@dataclass
class RawTracks:
    fps: float
    n_frames: int
    foot_px: dict[int, dict[int, tuple[float, float]]] = field(default_factory=dict)   # tid -> frame -> px
    colour: dict[int, list[np.ndarray]] = field(default_factory=dict)                  # tid -> HSV samples
    H: list[Optional[np.ndarray]] = field(default_factory=list)                       # image->field per frame


def process_video(video_path: str | Path, calibration_path: str | Path,
                  cfg: VideoConfig = VideoConfig()) -> RawTracks:
    import cv2
    from ultralytics import YOLO

    calib = json.loads(Path(calibration_path).read_text())["keyframes"]
    key_H = {int(k): cv2.findHomography(np.float32(v["image"]), np.float32(v["field"]), cv2.RANSAC)[0]
             for k, v in calib.items()}

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    model = YOLO(cfg.model)
    orb = cv2.ORB_create(cfg.orb_features)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    raw = RawTracks(fps=fps, n_frames=0)
    prev_gray = prev_kp = prev_des = None
    H_cur = None
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        res = model.track(img, persist=True, tracker=cfg.tracker, classes=[0], conf=cfg.conf, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes is not None and res.boxes.id is not None else []

        # --- camera motion: mask out people so features come from the turf/markings
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes.astype(int):
            mask[max(0, y1):y2, max(0, x1):x2] = 0
        kp, des = orb.detectAndCompute(gray, mask)
        if f in key_H:
            H_cur = key_H[f]
        elif H_cur is not None and prev_des is not None and des is not None:
            m = matcher.match(des, prev_des)
            if len(m) >= 12:
                src = np.float32([kp[x.queryIdx].pt for x in m])
                dst = np.float32([prev_kp[x.trainIdx].pt for x in m])
                M, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)   # img_t -> img_{t-1}
                if M is not None:
                    H_cur = H_cur @ M
        raw.H.append(None if H_cur is None else H_cur.copy())
        prev_gray, prev_kp, prev_des = gray, kp, des

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for (x1, y1, x2, y2), tid in zip(boxes, ids):
            raw.foot_px.setdefault(tid, {})[f] = ((x1 + x2) / 2, y2)
            # torso = middle band of the box
            ty1, ty2 = int(y1 + 0.2 * (y2 - y1)), int(y1 + 0.5 * (y2 - y1))
            crop = hsv[ty1:ty2, int(x1):int(x2)].reshape(-1, 3)
            if len(crop):
                raw.colour.setdefault(tid, []).append(np.median(crop, axis=0))
        f += 1
    raw.n_frames = f
    cap.release()
    return raw


def to_play(raw: RawTracks, play_id: str, offense_team: str, events: dict[str, int],
            id_map: dict[int, str] | None = None, team_names: tuple[str, str] = ("A", "B"),
            cfg: VideoConfig = VideoConfig()) -> Play:
    """Project to field space, split teams, resample to cfg.out_fps.
    `events` are in *output* frame indices (e.g. from detect_snap or a tagger)."""
    step = raw.fps / cfg.out_fps
    T = int(raw.n_frames / step)
    min_len = cfg.min_track_s * raw.fps
    tracks, cols = {}, {}
    for tid, pts in raw.foot_px.items():
        if len(pts) < min_len:
            continue
        arr = np.full((T, 2), np.nan)
        for t in range(T):
            src = int(round(t * step))
            if src in pts and src < len(raw.H) and raw.H[src] is not None:
                arr[t] = _apply(raw.H[src], pts[src])
        good = ~np.isnan(arr[:, 0])
        if good.sum() < 3:
            continue
        arr = _fill(arr, good, int(cfg.max_gap_s * cfg.out_fps))
        pid = (id_map or {}).get(tid, f"trk{tid}")
        tracks[pid] = arr
        cols[pid] = np.median(raw.colour.get(tid, [np.zeros(3)]), axis=0)

    teams = _split_teams(cols, team_names)
    return Play(play_id=play_id, fps=cfg.out_fps, tracks=tracks, teams=teams,
                positions={p: "?" for p in tracks}, offense=offense_team, events=events,
                meta={"source": "all22-video", "comms_tagged": False})


def detect_snap(play: Play, line_x: float | None = None) -> int:
    """Heuristic: first frame where median speed of players within 3 yd of the
    line of scrimmage jumps above 1.5 yd/s after a quiet period."""
    pos = np.stack(list(play.tracks.values()))            # (P, T, 2)
    spd = np.linalg.norm(np.gradient(pos, axis=1), axis=2) * play.fps
    if line_x is None:
        line_x = float(np.nanmedian(pos[:, 0, 0]))
    near = np.abs(pos[:, 0, 0] - line_x) < 3
    med = np.nanmedian(spd[near] if near.any() else spd, axis=0)
    quiet = 0
    for t, s in enumerate(med):
        quiet = quiet + 1 if s < 0.5 else 0
        if s > 1.5 and quiet == 0 and t > 0 and med[t - 1] < 0.8:
            return t
    return int(np.argmax(med > 1.5))


def _apply(H, p):
    v = H @ np.array([p[0], p[1], 1.0])
    return v[:2] / v[2]


def _fill(arr, good, max_gap):
    idx = np.flatnonzero(good)
    out = arr.copy()
    for c in range(2):
        out[:, c] = np.interp(np.arange(len(arr)), idx, arr[idx, c])
    # Gaps longer than max_gap are still linearly bridged (metrics need finite
    # positions) but should be treated as low-confidence; see longest_gap().
    out[:idx[0]] = arr[idx[0]]
    out[idx[-1] + 1:] = arr[idx[-1]]
    return out


def _split_teams(cols: dict[str, np.ndarray], names: tuple[str, str]) -> dict[str, str]:
    if len(cols) < 2:
        return {p: names[0] for p in cols}
    from sklearn.cluster import KMeans
    ids = list(cols)
    X = np.stack([cols[i] for i in ids])
    # hue is circular; embed it so red (0) and red (179) cluster together
    h = X[:, 0] / 180 * 2 * np.pi
    feats = np.column_stack([np.cos(h) * X[:, 1] / 255, np.sin(h) * X[:, 1] / 255, X[:, 2] / 255])
    lab = KMeans(2, n_init=10, random_state=0).fit_predict(feats)
    return {i: names[l] for i, l in zip(ids, lab)}
