"""Reaction-time estimation.

Reaction time = player response start - opponent action start   (milliseconds)

Three honest outcomes:
  * "manual"      - an authorised user marked both timestamps on the results page
  * "auto"        - EXPERIMENTAL: motion onset in the part of the frame in front of the player,
                    before the player's own first movement
  * "unavailable" - the trigger (or response) could not be established
No value is ever invented: implausible results (outside config.REACTION min/max) are rejected.
"""
import cv2
import numpy as np
import config


class OpponentMotion:
    """Frame-difference energy on BOTH sides of the player's bounding box.

    The facing direction is only known after the whole video is read, so both sides are recorded
    and the correct one (the side the player faces) is chosen later with pick().
    """

    def __init__(self):
        self.prev = None
        self.left, self.right = [], []

    def update(self, bgr, bbox_left_x, bbox_right_x):
        h, w0 = bgr.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(bgr, (160, max(int(160 * h / w0), 8))), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        el = er = np.nan
        if self.prev is not None and bbox_left_x is not None:
            w = gray.shape[1]
            lx = int(np.clip(bbox_left_x / w0 * w, 0, w)); rx = int(np.clip(bbox_right_x / w0 * w, 0, w))
            diff = cv2.absdiff(gray, self.prev)
            dl, dr = diff[:, :max(lx - 4, 0)], diff[:, min(rx + 4, w):]
            if dl.size > 200:
                el = float(dl.mean())
            if dr.size > 200:
                er = float(dr.mean())
        self.left.append(el); self.right.append(er)
        self.prev = gray

    def pick(self, facing):
        """Energy series of the region in FRONT of the player (None if facing unknown)."""
        if facing > 0:
            return self.right
        if facing < 0:
            return self.left
        return None


def detect_trigger(energy, fps, response_s):
    """First sustained rise of opponent-region motion before the player's response. -> seconds or None."""
    cfg = config.REACTION
    e = np.array(energy, dtype=float)
    if response_s is None or np.isnan(e).mean() > 0.5 or len(e) < fps * 1.0:
        return None
    n_base = max(int(cfg["baseline_s"] * fps), 5)
    base = e[:n_base]; base = base[~np.isnan(base)]
    if len(base) < 3:
        return None
    med = np.median(base); mad = np.median(np.abs(base - med)) + 0.05
    thr = med + cfg["mad_factor"] * mad
    end = int(response_s * fps)
    run = 0
    for i in range(n_base, min(end, len(e))):
        run = run + 1 if (not np.isnan(e[i]) and e[i] > thr) else 0
        if run >= cfg["sustain_frames"]:
            return (i - cfg["sustain_frames"] + 1) / fps
    return None


def make_result(trigger_s, response_s, source):
    """Validate and convert to ms. Returns the dict stored in the database/UI."""
    if trigger_s is None or response_s is None:
        return unavailable("Opponent trigger or player response could not be detected.")
    ms = (response_s - trigger_s) * 1000.0
    if ms < config.REACTION["min_ms"] or ms > config.REACTION["max_ms"]:
        return unavailable(f"The marked/detected events give {ms:.0f} ms, which is outside the plausible range "
                           f"({config.REACTION['min_ms']}-{config.REACTION['max_ms']} ms).")
    return {"status": source, "ms": round(ms), "trigger_s": round(trigger_s, 3), "response_s": round(response_s, 3), "reason": None}


def unavailable(reason):
    return {"status": "unavailable", "ms": None, "trigger_s": None, "response_s": None, "reason": reason}


def estimate_auto(energy, fps, response_s):
    t = detect_trigger(energy, fps, response_s)
    if t is None:
        return unavailable("No opponent action could be detected before the player's first movement "
                           "(single-camera pose tracking cannot follow the opponent). Use manual marking instead.")
    return make_result(t, response_s, "auto")
