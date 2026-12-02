"""Central configuration for Fencing Vision.

Everything a beginner may want to tune lives here (or in reference_rules.json).
"""
import os

# Light mode for small free servers (e.g. Render free = 512 MB RAM): set FV_LIGHT=1
LIGHT = os.environ.get("FV_LIGHT") == "1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- paths
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
FRAMES_DIR = os.path.join(BASE_DIR, "frames")          # annotated key frames
DB_PATH = os.path.join(BASE_DIR, "database", "fencing_vision.db")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "attack_type_model.joblib")
GATE_PATH = os.path.join(MODEL_DIR, "attack_gate.json")
RULES_PATH = os.path.join(BASE_DIR, "reference_rules.json")
MFAD_DIR = os.path.join(BASE_DIR, "datasets", "raw", "MFAD")
PROCESSED_DIR = os.path.join(BASE_DIR, "datasets", "processed")

# ---------------------------------------------------------------- upload
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
MAX_UPLOAD_MB = 40 if LIGHT else 300
MAX_VIDEO_SECONDS = 20 if LIGHT else 120          # longer videos are rejected (keeps demo fast)
MIN_VIDEO_SECONDS = 1.0
SECRET_KEY = os.environ.get("FV_SECRET_KEY", "dev-secret-change-me")

# ---------------------------------------------------------------- pose
POSE_MAX_WIDTH = 640             # frames are resized to this width before MediaPipe
POSE_TARGET_FPS = 15 if LIGHT else 30             # videos above this are sub-sampled
POSE_MODEL_COMPLEXITY = 1        # keep 1: level 1 is bundled in the pip package, 0 and 2 download a file at runtime
POSE_MIN_DETECTION_CONF = 0.5
POSE_MIN_TRACKING_CONF = 0.5
JOINT_MIN_VISIBILITY = 0.5       # a landmark below this is treated as missing
MIN_POSE_COVERAGE = 0.40         # below this fraction of frames -> "athlete not visible"
GOOD_POSE_COVERAGE = 0.70        # below this -> movement may be shown but performance is "Unable to Evaluate"

# ---------------------------------------------------------------- movement analysis
# Hysteresis thresholds on horizontal body speed (in torso-lengths per second).
MOTION = {
    "speed_on": 0.50,
    "speed_off": 0.25,
    "min_segment_s": 0.15,
    "merge_gap_s": 0.20,
    "min_step_disp": 0.25,       # torso-lengths of net travel to call it an advance/retreat
    "recovery_window_s": 1.0,    # backward movement right after a lunge = recovery, not a retreat
    "advance_to_attack_s": 1.5,  # advance followed by an attack within this time = attacking sequence
    "facing_min_agreement": 0.70,
    "model_min_confidence": 0.55,
}

# ---------------------------------------------------------------- reaction time
REACTION = {
    "min_ms": 100,               # anything faster is not physiologically plausible -> unavailable
    "max_ms": 1500,
    "baseline_s": 0.5,
    "sustain_frames": 3,
    "mad_factor": 6.0,
}
