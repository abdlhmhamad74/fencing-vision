"""Movement segmentation + recognition + offensive/defensive mapping.

Pipeline for one video (all numbers in torso-lengths so camera distance does not matter):
  1. facing direction   (user choice, or nose-vs-shoulders in profile view)
  2. body-speed signal  -> hysteresis threshold -> movement SEGMENTS
  3. per segment: net travel along the facing direction + 3D pose metrics
  4. attack gate (thresholds derived from MFAD)  -> "Lunge / Attack"
     else forward travel -> "Advance", backward travel -> "Retreat"
  5. if attack: MFAD-trained model says lunge / one-step-forward lunge / fleche (with confidence)
  6. tactical mapping (see tactical_label) - never guessed from footwork alone.

ASSUMPTIONS (shown to the user): static camera, side/profile view, one fencer in frame.
"""
import json, os
import numpy as np
import config
from services import feature_extractor as fx

_MODEL = {"loaded": False, "bundle": None, "gate": None}


def load_assets(force=False):
    """Load the trained model + attack gate once. Missing files never crash the app."""
    if _MODEL["loaded"] and not force:
        return _MODEL
    _MODEL["loaded"] = True
    try:
        import joblib
        if os.path.exists(config.MODEL_PATH):
            _MODEL["bundle"] = joblib.load(config.MODEL_PATH)
    except Exception:
        _MODEL["bundle"] = None
    try:
        with open(config.GATE_PATH) as fh:
            _MODEL["gate"] = json.load(fh)
    except Exception:
        _MODEL["gate"] = None
    return _MODEL


def model_status():
    a = load_assets()
    return {"model_loaded": a["bundle"] is not None, "gate_loaded": a["gate"] is not None}


# ------------------------------------------------------------------ facing direction
def estimate_facing(img_xy, user_choice="auto"):
    """img_xy: dict with nose_x, mid_sh_x arrays (NaN allowed). Returns (+1 right / -1 left / 0 unknown, source, agreement)."""
    if user_choice in ("left", "right"):
        return (1 if user_choice == "right" else -1), "user", 1.0
    d = img_xy["nose_x"] - img_xy["mid_sh_x"]
    d = d[~np.isnan(d)]
    if len(d) < 5:
        return 0, "unknown", 0.0
    signs = np.sign(d[np.abs(d) > 1e-6])
    if len(signs) == 0:
        return 0, "unknown", 0.0
    agree = float(max((signs > 0).mean(), (signs < 0).mean()))
    if agree < config.MOTION["facing_min_agreement"]:
        return 0, "unknown", agree
    return (1 if (signs > 0).mean() > 0.5 else -1), "auto", agree


# ------------------------------------------------------------------ segmentation
def body_speed(center_x, fps):
    """Horizontal body speed in torso-lengths/second (smoothed)."""
    x = fx.smooth(fx.interp_nans(center_x), fps, 0.15)
    v = np.gradient(x) * fps
    return x, np.abs(fx.smooth(v, fps, 0.15))


def find_segments(speed, fps):
    m = config.MOTION
    active, segs, start = False, [], 0
    for i, v in enumerate(speed):
        if not active and v >= m["speed_on"]:
            active, start = True, i
        elif active and v < m["speed_off"]:
            active = False
            segs.append([start, i])
    if active:
        segs.append([start, len(speed) - 1])
    merged = []
    for s in segs:                                         # merge segments separated by tiny gaps
        if merged and (s[0] - merged[-1][1]) / fps <= m["merge_gap_s"]:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [s for s in merged if (s[1] - s[0]) / fps >= m["min_segment_s"]]


# ------------------------------------------------------------------ recognition
def attack_gate(metrics):
    g = load_assets()["gate"]
    if g is None:
        return None, 0
    hits = [metrics["wpn_elbow_max"] >= g["wpn_elbow_max_min"], metrics["rear_knee_max"] >= g["rear_knee_max_min"],
            metrics["ankle_sep_gain"] >= g["ankle_sep_gain_min"], metrics["lead_knee_min"] <= g["lead_knee_min_max"]]
    return sum(hits) >= g.get("min_conditions_met", 3), sum(hits)


def predict_attack_type(sorted_series):
    b = load_assets()["bundle"]
    if b is None:
        return None
    try:
        x = fx.ml_features(sorted_series).reshape(1, -1)
        proba = b["model"].predict_proba(x)[0]
        order = np.argsort(proba)[::-1]
        return {"label": str(b["labels"][order[0]]), "confidence": float(proba[order[0]]),
                "all": {str(b["labels"][i]): round(float(proba[i]), 3) for i in range(len(proba))}}
    except Exception:
        return None


ATTACK_NAMES = {"lunge": "Lunge", "one_step_forward_lunge": "One-step forward lunge", "fleche": "Fleche (running attack)"}


def analyse_segments(canon, fps, center_x, facing, seg_pad_s=0.25):
    """canon (T,13,3) world skeleton, center_x (T,) body x in torso-lengths (image plane)."""
    x_s, speed = body_speed(center_x, fps)
    segs = find_segments(speed, fps)
    series_all = fx.compute_series(canon, fps)
    out, pad = [], int(round(seg_pad_s * fps))
    last_attack_end = -1e9
    for (a, b) in segs:
        lo, hi = max(0, a - pad), min(len(canon) - 1, b + pad)
        net = float((x_s[b] - x_s[a]) * facing) if facing else float(abs(x_s[b] - x_s[a]))
        win = {k: v[lo:hi + 1] for k, v in series_all.items()}
        srt = fx.sort_limbs(win)
        met = fx.window_metrics(srt)
        is_attack, hits = attack_gate(met)
        seg = {"start_s": round(a / fps, 2), "end_s": round(b / fps, 2), "duration_s": round((b - a) / fps, 2),
               "net_travel": round(net, 2), "peak_speed": round(float(speed[a:b + 1].max()), 2),
               "metrics": {k: round(v, 2) for k, v in met.items()}, "gate_hits": hits, "attack_type": None}
        t0 = a / fps
        if is_attack and net > 0:
            seg["movement"] = "Lunge / Attack"
            pred = predict_attack_type(srt)
            if pred and pred["confidence"] >= config.MOTION["model_min_confidence"]:
                seg["attack_type"] = {"name": ATTACK_NAMES.get(pred["label"], pred["label"]),
                                      "confidence": round(pred["confidence"], 2), "all": pred["all"]}
            elif pred:
                seg["attack_type"] = {"name": "Uncertain", "confidence": round(pred["confidence"], 2), "all": pred["all"]}
            last_attack_end = b / fps
        elif facing == 0:
            seg["movement"] = "Body movement (direction unknown)"
        elif net >= config.MOTION["min_step_disp"]:
            seg["movement"] = "Advance"
        elif net <= -config.MOTION["min_step_disp"]:
            if t0 - last_attack_end <= config.MOTION["recovery_window_s"]:
                seg["movement"] = "Recovery (after attack)"
            else:
                seg["movement"] = "Retreat"
        else:
            seg["movement"] = "Small adjustment"
        seg["_window"] = (lo, hi)
        out.append(seg)
    return out, series_all, x_s, speed


# ------------------------------------------------------------------ tactical mapping
def tactical_label(segments, trigger_s=None):
    """Offensive / Defensive / Uncertain with an explanation. Footwork alone is never enough."""
    attacks = [s for s in segments if s["movement"] == "Lunge / Attack"]
    adv = [s for s in segments if s["movement"] == "Advance"]
    ret = [s for s in segments if s["movement"] == "Retreat"]
    if attacks:
        pre = [a for a in adv if 0 <= attacks[0]["start_s"] - a["end_s"] <= config.MOTION["advance_to_attack_s"]]
        why = "An attacking action (lunge-type extension) was detected."
        if pre:
            why = "An advance followed by an attacking action (advance-lunge sequence) was detected."
        return "Offensive", why
    if ret and trigger_s is not None and any(r["start_s"] >= trigger_s for r in ret):
        return "Defensive", "A retreat started after a marked/detected opponent action, so it is treated as a response."
    if ret or adv:
        what = "retreat" if ret else "advance"
        return "Uncertain", (f"Only a footwork {what} was detected. Footwork alone does not show tactical intention "
                             "(an advance is not always an attack, a retreat is not always a defence).")
    return "Uncertain", "No clear movement was detected."


def primary_segment(segments):
    if not segments:
        return None
    pri = {"Lunge / Attack": 3, "Advance": 2, "Retreat": 2, "Body movement (direction unknown)": 1}
    return max(segments, key=lambda s: (pri.get(s["movement"], 0), abs(s["net_travel"])))
