"""Fog level + radar-priority estimate from a single camera frame.

Uses the transmission t = exp(-gamma*d) of the CISACC/atmospheric-scattering model, estimated with the
dark-channel prior, plus global contrast as a second cue. extinction = 1 - t (0 = clear, 1 = opaque).

The thresholds are heuristic and meant to be calibrated against a visibility meter or radar at site.
"""
import cv2
import numpy as np

import lantern_sim as sim

# (upper bound of extinction %, label, approx. visibility class)
LEVELS = [
    (20, "CLEAR", "> 200 m"),
    (45, "LIGHT FOG", "100-200 m"),
    (65, "MODERATE FOG", "40-100 m"),
    (80, "DENSE FOG", "10-40 m"),
    (101, "ZERO VISIBILITY", "< 10 m (Cat IIIc)"),
]
LEVEL_COLORS = [(0, 200, 0), (0, 200, 200), (0, 165, 255), (0, 80, 255), (0, 0, 220)]


def estimate(img_bgr):
    """Return dict(extinction_pct, level_idx, level, visibility, transmission, contrast)."""
    h, w = img_bgr.shape[:2]
    s = 320 / max(h, w)
    full = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    # far-field cue: fog erases detail with distance, so the mid-frame (far) texture shrinks relative to the
    # near-ground texture. Catches scenes where sharp foreground hides dense fog further out.
    g = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edges = np.sqrt(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2)
    fh = full.shape[0]
    far_ratio = edges[int(.35 * fh):int(.55 * fh)].mean() / (edges[int(.8 * fh):].mean() + 1e-6)
    edge_cue = float(np.clip(1 - far_ratio / 0.9, 0, 1) * 100)

    # sky/cloud always looks "hazy" to the dark-channel prior; vehicles and ground are what matter
    small = full[int(0.35 * fh):]
    f = small.astype(np.float32) / 255.0
    dc = sim.dark_channel(f, 9)
    n = max(int(dc.size * 0.001), 1)
    A = f.reshape(-1, 3)[np.argsort(dc.ravel())[-n:]].max(axis=0)
    t = 1.0 - 0.95 * sim.dark_channel(f / np.maximum(A, 1e-3), 9)
    t_med = float(np.clip(np.median(t), 0.05, 1.0))

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(gray, [2, 98])
    contrast = float((hi - lo) / 255.0)  # a hazy scene has a narrow histogram

    # transmission carries most of the signal; low contrast pushes toward denser fog
    ext = 0.7 * (1 - t_med) + 0.3 * (1 - min(1.0, contrast / 0.8))
    ext_pct = float(max(np.clip(ext, 0, 1) * 100, 0.9 * edge_cue))
    idx = next(i for i, (hi_, _, _) in enumerate(LEVELS) if ext_pct < hi_)
    return {"extinction_pct": ext_pct, "level_idx": idx, "level": LEVELS[idx][1],
            "visibility": LEVELS[idx][2], "transmission": t_med, "contrast": contrast, "edge_cue": edge_cue}


CLOSEUP_PERSON_AREA = 0.12  # a person box filling this much of the frame is a selfie/close-up, not a site hazard ahead


def forward_scores(dets):
    """dets: iterable of (area_fraction, is_person, score). Returns (scores that count as forward vision, ignored count).
    Close-up people are excluded so a face in the cab can't make the camera look confident in a fog wall."""
    scores, ignored = [], 0
    for area, is_person, score in dets:
        if is_person and area >= CLOSEUP_PERSON_AREA:
            ignored += 1
        else:
            scores.append(score)
    return scores, ignored


def radar_decision(fog, vision_scores, ignored=0):
    """Which sensor should lead. vision_scores = scores of detections that count (see forward_scores)."""
    name, reason, tier = _decide(fog, vision_scores)
    if ignored:
        reason += f" [{ignored} close-up person ignored]"
    return name, reason, tier


def _decide(fog, vision_scores):
    best = max(vision_scores) if len(vision_scores) else 0.0
    lvl = fog["level_idx"]
    if lvl >= 4:
        return "RADAR PRIORITY", f"zero visibility: camera cannot be trusted (vision conf {best:.0%})", 2
    if lvl == 3:
        return "RADAR PRIORITY", f"dense fog (vision conf {best:.0%}); camera only cross-checks", 2
    if lvl == 2:
        if best < 0.5:
            return "RADAR PRIORITY", f"moderate fog and weak vision confidence ({best:.0%})", 2
        return "FUSE: RADAR + CAMERA", f"moderate fog, vision conf {best:.0%}: cross-validate both", 1
    return "CAMERA PRIMARY", "good visibility: radar on standby", 0


DECISION_COLORS = [(0, 160, 0), (0, 165, 255), (0, 0, 220)]


def banner(vis, fog, decision):
    """Draw a two-line status bar at the bottom of the frame."""
    h, w = vis.shape[:2]
    name, reason, tier = decision
    bar = 54
    cv2.rectangle(vis, (0, h - bar), (w, h), (20, 20, 20), -1)
    cv2.rectangle(vis, (0, h - bar), (10, h), LEVEL_COLORS[fog["level_idx"]], -1)
    cv2.putText(vis, f"FOG: {fog['level']}  extinction {fog['extinction_pct']:.0f}%  vis {fog['visibility']}",
                (18, h - 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"{name}: {reason}", (18, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                DECISION_COLORS[tier], 2, cv2.LINE_AA)
    return vis
