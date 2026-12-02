"""Feature extraction shared by TRAINING (MFAD Kinect skeletons) and INFERENCE (MediaPipe).

Why a "canonical skeleton"?
    MFAD uses an 18-joint Kinect/COCO layout in millimetres, MediaPipe uses 33 landmarks
    in metres. Both are converted to the same 13 joints. Only features that do NOT depend on
    camera position, camera angle, absolute scale, left/right handedness or frame rate
    are given to the machine-learning model:
        * 3D joint angles (knee, hip, elbow, shoulder)
        * ankle separation divided by torso length
        * time-normalised curves (every movement is resampled to the same number of points)
    Limbs are sorted into LEAD / REAR leg and WEAPON / OTHER arm per movement window,
    so a left-handed fencer looks the same as a right-handed one.
"""
import numpy as np

# 13 canonical joints, index order is fixed.
JOINTS = ["neck", "r_sh", "r_el", "r_wr", "l_sh", "l_el", "l_wr",
          "r_hip", "r_knee", "r_ank", "l_hip", "l_knee", "l_ank"]
J = {name: i for i, name in enumerate(JOINTS)}

# MFAD (COCO-18 layout, verified against the data: neck, R/L arm, R/L leg ...)
_COCO18_TO_CANON = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
# MediaPipe Pose indices
_MP = dict(l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16,
           l_hip=23, r_hip=24, l_knee=25, r_knee=26, l_ank=27, r_ank=28)

N_RESAMPLE = 10          # points per curve for the ML feature vector
SMOOTH_SECONDS = 0.08


# ------------------------------------------------------------------ conversions
def from_coco18(sk):
    """(T,18,3) MFAD skeleton -> (T,13,3) canonical."""
    return np.asarray(sk, dtype=float)[:, _COCO18_TO_CANON, :]


def from_mediapipe(world):
    """(T,33,3) MediaPipe world landmarks (NaN where missing) -> (T,13,3) canonical."""
    w = np.asarray(world, dtype=float)
    out = np.full((w.shape[0], len(JOINTS), 3), np.nan)
    out[:, J["neck"]] = (w[:, _MP["l_sh"]] + w[:, _MP["r_sh"]]) / 2.0
    for name, idx in _MP.items():
        out[:, J[name]] = w[:, idx]
    return out


# ------------------------------------------------------------------ small helpers
def interp_nans(x):
    """Linear interpolation over NaN gaps (per column). Leading/trailing NaNs are held."""
    x = np.array(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    else:
        squeeze = False
    flat = x.reshape(x.shape[0], -1)
    t = np.arange(flat.shape[0])
    for c in range(flat.shape[1]):
        col = flat[:, c]
        ok = ~np.isnan(col)
        if ok.sum() == 0:
            continue
        flat[:, c] = np.interp(t, t[ok], col[ok])
    x = flat.reshape(x.shape)
    return x[:, 0] if squeeze else x


def smooth(x, fps, seconds=SMOOTH_SECONDS):
    """Centred moving average; window is defined in seconds so it works at any FPS."""
    k = max(3, int(round(seconds * fps)))
    if k % 2 == 0:
        k += 1
    if x.shape[0] < k:
        return x
    pad = k // 2
    xp = np.pad(x, [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    ker = np.ones(k) / k
    if x.ndim == 1:
        return np.convolve(xp, ker, mode="valid")
    return np.stack([np.convolve(xp[:, c], ker, mode="valid") for c in range(x.shape[1])], axis=1)


def angle_deg(a, b, c):
    """Angle at b (degrees) between segments b->a and b->c. Inputs (T,3)."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


# ------------------------------------------------------------------ per-frame series
def compute_series(canon, fps):
    """canon (T,13,3) -> dict of 1-D time series (T,). Missing joints must be NaN."""
    s = interp_nans(canon.reshape(canon.shape[0], -1)).reshape(canon.shape)
    s = smooth(s.reshape(s.shape[0], -1), fps).reshape(s.shape)
    g = lambda n: s[:, J[n]]
    mid_hip = (g("r_hip") + g("l_hip")) / 2.0
    torso_vec = g("neck") - mid_hip
    torso = np.linalg.norm(torso_vec, axis=1)
    torso_ref = float(np.median(torso)) or 1.0
    lean = np.degrees(np.arccos(np.clip(np.abs(torso_vec[:, 1]) / (torso + 1e-9), 0, 1)))
    return {
        "knee_r": angle_deg(g("r_hip"), g("r_knee"), g("r_ank")),
        "knee_l": angle_deg(g("l_hip"), g("l_knee"), g("l_ank")),
        "hip_r": angle_deg(g("r_sh"), g("r_hip"), g("r_knee")),
        "hip_l": angle_deg(g("l_sh"), g("l_hip"), g("l_knee")),
        "elbow_r": angle_deg(g("r_sh"), g("r_el"), g("r_wr")),
        "elbow_l": angle_deg(g("l_sh"), g("l_el"), g("l_wr")),
        "sh_r": angle_deg(g("r_hip"), g("r_sh"), g("r_el")),
        "sh_l": angle_deg(g("l_hip"), g("l_sh"), g("l_el")),
        "ankle_sep": np.linalg.norm(g("r_ank") - g("l_ank"), axis=1) / torso_ref,
        "lean": lean,
    }


def sort_limbs(series):
    """Re-label limbs as lead/rear leg and weapon/other arm (handedness-free)."""
    lead = "r" if np.min(series["knee_r"]) < np.min(series["knee_l"]) else "l"
    rear = "l" if lead == "r" else "r"
    wpn = "r" if np.max(series["elbow_r"]) > np.max(series["elbow_l"]) else "l"
    oth = "l" if wpn == "r" else "r"
    return {
        "lead_knee": series[f"knee_{lead}"], "rear_knee": series[f"knee_{rear}"],
        "lead_hip": series[f"hip_{lead}"], "rear_hip": series[f"hip_{rear}"],
        "wpn_elbow": series[f"elbow_{wpn}"], "oth_elbow": series[f"elbow_{oth}"],
        "wpn_sh": series[f"sh_{wpn}"], "oth_sh": series[f"sh_{oth}"],
        "ankle_sep": series["ankle_sep"], "lean": series["lean"],
        "_lead_side": lead, "_weapon_side": wpn,
    }


CURVES = ["lead_knee", "rear_knee", "lead_hip", "rear_hip", "wpn_elbow", "oth_elbow",
          "wpn_sh", "oth_sh", "ankle_sep"]


def window_metrics(sorted_series):
    """Scalar descriptors of one movement window (used by rules and by reference-range derivation)."""
    s = sorted_series
    return {
        "lead_knee_min": float(np.min(s["lead_knee"])),
        "rear_knee_max": float(np.max(s["rear_knee"])),
        "wpn_elbow_max": float(np.max(s["wpn_elbow"])),
        "ankle_sep_max": float(np.max(s["ankle_sep"])),
        "ankle_sep_gain": float(np.max(s["ankle_sep"]) - np.min(s["ankle_sep"])),
        "lean_max": float(np.max(s["lean"])),
    }


def ml_features(sorted_series, n=N_RESAMPLE):
    """Fixed-length vector for the classifier: resampled curves + min/max/range + timing."""
    feats = []
    for name in CURVES:
        c = np.asarray(sorted_series[name], dtype=float)
        t_old = np.linspace(0, 1, len(c))
        feats.extend(np.interp(np.linspace(0, 1, n), t_old, c))
        feats.extend([c.min(), c.max(), c.max() - c.min(),
                      float(np.argmin(c)) / max(len(c) - 1, 1),
                      float(np.argmax(c)) / max(len(c) - 1, 1)])
    return np.asarray(feats, dtype=float)


def feature_names(n=N_RESAMPLE):
    names = []
    for c in CURVES:
        names += [f"{c}_t{i}" for i in range(n)]
        names += [f"{c}_min", f"{c}_max", f"{c}_range", f"{c}_t_of_min", f"{c}_t_of_max"]
    return names
