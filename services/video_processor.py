"""Orchestrates one analysis: video -> pose -> movement -> performance -> reaction time -> result dict.

analyze() NEVER raises: every failure becomes a readable {"ok": False, "error": ...} so one broken
video can not crash the website.
"""
import os
import numpy as np
import cv2
import config
from services import feature_extractor as fx
from services import movement_classifier as mc
from services import performance_evaluator as pe
from services import reaction_time as rt
from services.pose_detector import PoseDetector, PoseUnavailable, draw_skeleton, KEY_IDS

STAGES = ["Reading Video", "Extracting Pose", "Analyzing Movement", "Evaluating Performance", "Preparing Results"]


class VideoError(Exception):
    """A problem the user can understand (bad file, no athlete, ...)."""


# ------------------------------------------------------------------ helpers
def probe_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise VideoError("The video could not be opened. It may be corrupted or in an unsupported format (use MP4/H.264).")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise VideoError("The video has no readable frames (file corrupted or empty).")
    notes = []
    if not (1 < fps < 241):
        fps = 30.0
        notes.append("The video did not report a valid frame rate; 30 FPS was assumed, so millisecond values may be inaccurate.")
    if n <= 0:
        raise VideoError("The video reports zero frames.")
    dur = n / fps
    if dur < config.MIN_VIDEO_SECONDS:
        raise VideoError(f"The video is too short ({dur:.1f}s). Upload at least {config.MIN_VIDEO_SECONDS:.0f} second of movement.")
    if dur > config.MAX_VIDEO_SECONDS:
        raise VideoError(f"The video is too long ({dur:.0f}s). The limit is {config.MAX_VIDEO_SECONDS}s - please trim it.")
    h, w = frame.shape[:2]
    return {"fps": fps, "frames": n, "duration_s": round(dur, 2), "width": w, "height": h, "notes": notes}


def _resize(frame):
    h, w = frame.shape[:2]
    if w <= config.POSE_MAX_WIDTH:
        return frame
    s = config.POSE_MAX_WIDTH / w
    return cv2.resize(frame, (config.POSE_MAX_WIDTH, int(h * s)), interpolation=cv2.INTER_AREA)


def _downsample(arr, n=300):
    arr = np.asarray(arr, dtype=float)
    if len(arr) <= n:
        idx = np.arange(len(arr))
    else:
        idx = np.linspace(0, len(arr) - 1, n).astype(int)
    return [None if np.isnan(v) else round(float(v), 3) for v in arr[idx]], idx


# ------------------------------------------------------------------ main entry
def analyze(analysis_id, video_path, options, progress=lambda stage, pct: None):
    try:
        return _analyze(analysis_id, video_path, options or {}, progress)
    except VideoError as exc:
        return {"ok": False, "error": str(exc)}
    except PoseUnavailable as exc:
        return {"ok": False, "error": str(exc)}
    except MemoryError:
        return {"ok": False, "error": "The video is too large to process on this computer. Try a shorter clip."}
    except Exception as exc:  # last safety net
        return {"ok": False, "error": f"Unexpected processing error: {type(exc).__name__}: {exc}"}


def _analyze(analysis_id, video_path, options, progress):
    # ---------------- stage 1: reading
    progress(STAGES[0], 2)
    info = probe_video(video_path)
    fps, total = info["fps"], info["frames"]
    stride = max(1, int(round(fps / config.POSE_TARGET_FPS)))
    eff_fps = fps / stride
    notes = list(info["notes"])

    # ---------------- stage 2: pose extraction
    detector = PoseDetector()
    opp = rt.OpponentMotion()
    cap = cv2.VideoCapture(video_path)
    imgs, worlds, times, fidx = [], [], [], []
    i = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % stride:
                continue
            small = _resize(frame)
            img, wld = detector.process(small)
            imgs.append(img if img is not None else np.full((33, 3), np.nan))
            worlds.append(wld if wld is not None else np.full((33, 3), np.nan))
            times.append(i / fps); fidx.append(i)
            if img is not None:
                v = img[KEY_IDS[1:]]
                good = v[v[:, 2] > config.JOINT_MIN_VISIBILITY]
                opp.update(small, float(good[:, 0].min()), float(good[:, 0].max())) if len(good) else opp.update(small, None, None)
            else:
                opp.update(small, None, None)
            if len(times) % 10 == 0:
                progress(STAGES[1], 5 + int(65 * min(i / max(total - 1, 1), 1.0)))
    finally:
        cap.release()
        detector.close()
    if len(times) < 5:
        raise VideoError("Too few frames could be read from the video.")
    imgs, worlds = np.array(imgs), np.array(worlds)
    times, fidx = np.array(times), np.array(fidx)
    detected = ~np.isnan(imgs[:, 0, 0])
    coverage = float(detected.mean())
    if coverage < config.MIN_POSE_COVERAGE:
        raise VideoError(f"The athlete is not clearly visible: a body pose was found in only {coverage * 100:.0f}% of frames. "
                         "Film the whole body from the side, with good light and a static camera.")
    quality = "good" if coverage >= config.GOOD_POSE_COVERAGE else "limited"
    if quality == "limited":
        notes.append("Pose detection was unreliable in many frames, so performance can not be evaluated.")

    # ---------------- stage 3: movement analysis
    progress(STAGES[2], 72)
    mid_sh = (imgs[:, 11, :2] + imgs[:, 12, :2]) / 2
    mid_hip = (imgs[:, 23, :2] + imgs[:, 24, :2]) / 2
    torso_px = np.nanmedian(np.linalg.norm(mid_sh - mid_hip, axis=1))
    if not np.isfinite(torso_px) or torso_px < 10:
        raise VideoError("The athlete appears too small in the frame to analyse. Move the camera closer.")
    center_x = mid_hip[:, 0] / torso_px
    facing, face_src, agree = mc.estimate_facing({"nose_x": imgs[:, 0, 0], "mid_sh_x": mid_sh[:, 0]}, options.get("facing", "auto"))
    if facing == 0:
        notes.append("Facing direction could not be determined (use a side view, or choose Left/Right on the upload page). "
                     "Advance/retreat can not be told apart.")
    canon = fx.from_mediapipe(worlds)
    segments, series_all, x_s, speed = mc.analyse_segments(canon, eff_fps, center_x, facing)
    primary = mc.primary_segment(segments)

    # reaction time (auto, experimental)
    reaction = rt.unavailable("Facing direction unknown, so the opponent side of the frame is unknown.")
    trigger_s = None
    energy = opp.pick(facing)
    if energy is not None and segments:
        reaction = rt.estimate_auto(energy, eff_fps, segments[0]["start_s"])
        trigger_s = reaction["trigger_s"]
    elif energy is not None:
        reaction = rt.unavailable("No player movement was detected, so there is no response to measure.")

    category, why = mc.tactical_label(segments, trigger_s)

    # ---------------- stage 4: performance
    progress(STAGES[3], 86)
    perf = pe.evaluate(primary, coverage)

    # ---------------- stage 5: results
    progress(STAGES[4], 92)
    keyframes = _save_keyframes(analysis_id, video_path, fidx, imgs, segments, primary, eff_fps, fps)
    for s in segments:
        s.pop("_window", None)

    chart = _chart(times, x_s, speed, series_all, segments)
    result = {
        "ok": True,
        "video": {"fps": round(fps, 2), "analysis_fps": round(eff_fps, 2), "duration_s": info["duration_s"],
                  "frames_total": total, "frames_analyzed": int(len(times)), "width": info["width"], "height": info["height"]},
        "pose": {"coverage": round(coverage, 3), "quality": quality},
        "facing": {"direction": {1: "right", -1: "left", 0: "unknown"}[facing], "source": face_src, "agreement": round(agree, 2)},
        "category": {"label": category, "reason": why},
        "movement": {"primary": _movement_name(primary), "segments": segments},
        "performance": perf,
        "reaction": reaction,
        "observations": _observations(primary, series_all, quality),
        "suggestions": _suggestions(perf, quality, facing),
        "chart": chart,
        "keyframes": keyframes,
        "notes": notes,
        "model": {**mc.model_status(), "name": (mc.load_assets()["bundle"] or {}).get("model_name")},
    }
    progress(STAGES[4], 100)
    return result


# ------------------------------------------------------------------ result pieces
def _movement_name(seg):
    if not seg:
        return "No clear movement"
    name = seg["movement"]
    t = seg.get("attack_type")
    if t and t["name"] != "Uncertain":
        name += f" ({t['name']})"
    return name


def _observations(primary, series_all, quality):
    obs = []
    if primary:
        m = primary["metrics"]
        obs += [f"Front knee reached {m['lead_knee_min']:.0f}\u00b0 at its most bent.",
                f"Rear knee reached {m['rear_knee_max']:.0f}\u00b0 at its straightest.",
                f"Weapon-arm elbow reached {m['wpn_elbow_max']:.0f}\u00b0 (180\u00b0 = fully straight).",
                f"Feet were up to {m['ankle_sep_max']:.2f} torso-lengths apart.",
                f"Torso leaned at most {m['lean_max']:.0f}\u00b0 from vertical.",
                f"Net travel {primary['net_travel']:+.2f} torso-lengths in {primary['duration_s']:.2f}s (peak speed {primary['peak_speed']:.2f} torso-lengths/s)."]
        t = primary.get("attack_type")
        if t:
            obs.append(f"Attack-type model: {t['name']} (confidence {t['confidence'] * 100:.0f}%). "
                       "The model was trained on Kinect skeletons, so treat this as indicative.")
    else:
        obs.append("No movement segment was found, so no joint-angle summary is available.")
    return obs


def _suggestions(perf, quality, facing):
    s = []
    if perf["result"] == "Needs Improvement":
        s += perf["messages"]
    elif perf["result"] == "Correct":
        s.append("Measured values are inside the reference ranges - keep practising for consistency.")
    else:
        s += [m for m in perf["messages"]]
    if quality == "limited" or facing == 0:
        s.append("For better results: film from the side, whole body in frame, static camera, one fencer, good lighting.")
    return s


def _chart(times, x_s, speed, series_all, segments):
    srt = fx.sort_limbs(series_all)
    t, idx = _downsample(times)
    pick = lambda arr: _downsample(np.asarray(arr)[: len(times)])[0]
    return {
        "t": t,
        "series": {"Body position (torso-lengths)": pick(x_s - x_s[0]),
                   "Front knee angle (\u00b0)": pick(srt["lead_knee"]),
                   "Weapon elbow angle (\u00b0)": pick(srt["wpn_elbow"])},
        "segments": [{"start": s["start_s"], "end": s["end_s"], "label": s["movement"]} for s in segments],
    }


def _save_keyframes(analysis_id, video_path, fidx, imgs, segments, primary, eff_fps, fps):
    """Save up to 6 annotated frames (skeleton drawn). Never fails the analysis."""
    out_dir = os.path.join(config.FRAMES_DIR, str(analysis_id))
    frames = []
    try:
        os.makedirs(out_dir, exist_ok=True)
        want = []
        if primary:
            a, b = primary["start_s"], primary["end_s"]
            want = [("Start of movement", a), ("Mid movement", (a + b) / 2), ("End of movement", b)]
        want += [("Early frame", fidx[len(fidx) // 6] / fps), ("Middle frame", fidx[len(fidx) // 2] / fps), ("Late frame", fidx[5 * len(fidx) // 6] / fps)]
        cap = cv2.VideoCapture(video_path)
        used = set()
        for k, (cap_txt, t) in enumerate(want[:6]):
            j = int(np.argmin(np.abs(fidx / fps - t)))
            if j in used or np.isnan(imgs[j, 0, 0]):
                continue
            used.add(j)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx[j]))
            ok, frame = cap.read()
            if not ok:
                continue
            drawn = draw_skeleton(_resize(frame), imgs[j])
            name = f"kf_{k}.jpg"
            cv2.imwrite(os.path.join(out_dir, name), drawn, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames.append({"file": name, "caption": f"{cap_txt} ({fidx[j] / fps:.2f}s)"})
        cap.release()
    except Exception:
        pass
    return frames


# ------------------------------------------------------------------ manual reaction time
def apply_manual_reaction(result, trigger_s, response_s):
    """Update a stored result with manually marked timestamps. Returns the new result."""
    reaction = rt.make_result(trigger_s, response_s, "manual")
    result["reaction"] = reaction
    trig = reaction["trigger_s"] if reaction["status"] == "manual" else None
    label, why = mc.tactical_label(result["movement"]["segments"], trig)
    result["category"] = {"label": label, "reason": why}
    return result
