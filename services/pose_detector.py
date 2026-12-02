"""MediaPipe Pose wrapper. Returns plain numpy arrays so the rest of the code never touches MediaPipe."""
import cv2
import numpy as np
import config

# Landmarks we actually need (shoulders, elbows, wrists, hips, knees, ankles) + nose for facing direction.
KEY_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


class PoseUnavailable(RuntimeError):
    pass


class PoseDetector:
    def __init__(self):
        try:
            import mediapipe as mp
            self._mp = mp
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=config.POSE_MODEL_COMPLEXITY,
                smooth_landmarks=True, min_detection_confidence=config.POSE_MIN_DETECTION_CONF,
                min_tracking_confidence=config.POSE_MIN_TRACKING_CONF)
        except Exception as exc:   # missing package / unsupported python
            raise PoseUnavailable(f"MediaPipe Pose could not be started: {exc}")

    def process(self, bgr):
        """-> (img33x3 [x_px, y_px, visibility], world33x3 [metres]) or (None, None)."""
        h, w = bgr.shape[:2]
        res = self._pose.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.pose_landmarks or not res.pose_world_landmarks:
            return None, None
        img = np.array([[lm.x * w, lm.y * h, lm.visibility] for lm in res.pose_landmarks.landmark])
        wld = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_world_landmarks.landmark])
        vis = img[KEY_IDS, 2]
        if np.mean(vis > config.JOINT_MIN_VISIBILITY) < 0.6:      # most key joints not seen -> treat as "no athlete"
            return None, None
        return img, wld

    def close(self):
        try:
            self._pose.close()
        except Exception:
            pass


def draw_skeleton(bgr, img_landmarks):
    """Draw the tracked joints on a copy of the frame."""
    out = bgr.copy()
    conns = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
             (23, 25), (25, 27), (24, 26), (26, 28)]
    ok = lambda i: img_landmarks[i, 2] > config.JOINT_MIN_VISIBILITY
    for a, b in conns:
        if ok(a) and ok(b):
            cv2.line(out, tuple(int(v) for v in img_landmarks[a, :2]), tuple(int(v) for v in img_landmarks[b, :2]), (75, 162, 201), 3, cv2.LINE_AA)
    for i in KEY_IDS[1:]:
        if ok(i):
            cv2.circle(out, tuple(int(v) for v in img_landmarks[i, :2]), 5, (255, 255, 255), -1, cv2.LINE_AA)
    return out
