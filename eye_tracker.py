"""
eye_tracker.py

Wraps MediaPipe Face Mesh and turns one frame into a small set of features:

    face_found   : bool
    right_ear    : eye aspect ratio for the user's right eye
    left_ear     : eye aspect ratio for the user's left eye
    right_ratio  : horizontal gaze ratio for the right eye  (0.0 .. 1.0)
    left_ratio   : horizontal gaze ratio for the left eye    (0.0 .. 1.0)
    yaw_ratio    : rough head yaw, used only as a fallback signal
    landmarks    : raw MediaPipe landmark list, used for drawing

Eye aspect ratio (EAR) tells us how open an eye is. The gaze ratio tells us
where the iris sits between the two eye corners: about 0.5 is straight ahead,
lower or higher means the iris has moved toward one corner. Calibration later
decides which numbers mean LEFT, CENTER and RIGHT for this specific person.

The frame passed to process() is expected to already be mirrored (selfie
view), so the user's right eye appears on the right side of the image. Eyes
are then labeled by their x position, which avoids any confusion about
MediaPipe's internal left/right naming.
"""

import numpy as np
import mediapipe as mp

# Six point EAR landmark sets. Order per eye is:
#   [outer_corner, top_a, top_b, inner_corner, bottom_b, bottom_a]
EYE_A_EAR = [33, 160, 158, 133, 153, 144]
EYE_B_EAR = [362, 385, 387, 263, 373, 380]

# Corner landmarks used for the gaze ratio.
EYE_A_CORNERS = (33, 133)
EYE_B_CORNERS = (362, 263)

# Iris landmark ranges added by refine_landmarks.
IRIS_A_RANGE = range(468, 473)
IRIS_B_RANGE = range(473, 478)

# Head yaw reference points.
NOSE_TIP = 1
CHEEK_LEFT = 234
CHEEK_RIGHT = 454


class Features:
    __slots__ = (
        "face_found", "right_ear", "left_ear",
        "right_ratio", "left_ratio", "yaw_ratio", "landmarks",
    )

    def __init__(self):
        self.face_found = False
        self.right_ear = None
        self.left_ear = None
        self.right_ratio = None
        self.left_ratio = None
        self.yaw_ratio = None
        self.landmarks = None


class EyeTracker:
    def __init__(self, swap_eyes=False):
        self.swap_eyes = swap_eyes
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,       # needed for iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self):
        try:
            self.face_mesh.close()
        except Exception:
            pass

    # ---- helpers ----

    @staticmethod
    def _xy(lm, i):
        return np.array([lm[i].x, lm[i].y], dtype=np.float64)

    def _ear(self, lm, idx, w, h):
        p = [np.array([lm[i].x * w, lm[i].y * h], dtype=np.float64) for i in idx]
        vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
        horizontal = 2.0 * np.linalg.norm(p[0] - p[3])
        return float(vertical / horizontal) if horizontal > 1e-6 else 0.0

    @staticmethod
    def _hratio(c1, c2, point):
        x_min = min(c1[0], c2[0])
        x_max = max(c1[0], c2[0])
        if x_max - x_min < 1e-6:
            return 0.5
        return float(np.clip((point[0] - x_min) / (x_max - x_min), 0.0, 1.0))

    def _iris_center(self, lm, rng):
        pts = [self._xy(lm, i) for i in rng]
        return np.mean(pts, axis=0)

    # ---- main entry ----

    def process(self, frame_rgb):
        f = Features()
        result = self.face_mesh.process(frame_rgb)
        if not result.multi_face_landmarks:
            return f

        lm = result.multi_face_landmarks[0].landmark
        h, w = frame_rgb.shape[:2]

        a_out = self._xy(lm, EYE_A_CORNERS[0])
        a_in = self._xy(lm, EYE_A_CORNERS[1])
        b_out = self._xy(lm, EYE_B_CORNERS[1])
        b_in = self._xy(lm, EYE_B_CORNERS[0])
        a_mid = (a_out + a_in) / 2.0
        b_mid = (b_out + b_in) / 2.0

        iris_a = self._iris_center(lm, IRIS_A_RANGE)
        iris_b = self._iris_center(lm, IRIS_B_RANGE)
        # Match each iris to the nearer eye by x position.
        if abs(iris_a[0] - a_mid[0]) > abs(iris_b[0] - a_mid[0]):
            iris_a, iris_b = iris_b, iris_a

        ear_a = self._ear(lm, EYE_A_EAR, w, h)
        ear_b = self._ear(lm, EYE_B_EAR, w, h)
        ratio_a = self._hratio(a_out, a_in, iris_a)
        ratio_b = self._hratio(b_out, b_in, iris_b)

        eye_a = (ear_a, ratio_a)
        eye_b = (ear_b, ratio_b)

        # In a mirrored frame the user's right eye has the larger x.
        if a_mid[0] >= b_mid[0]:
            right, left = eye_a, eye_b
        else:
            right, left = eye_b, eye_a

        if self.swap_eyes:
            right, left = left, right

        f.face_found = True
        f.right_ear, f.right_ratio = right
        f.left_ear, f.left_ratio = left
        f.yaw_ratio = self._hratio(
            self._xy(lm, CHEEK_LEFT), self._xy(lm, CHEEK_RIGHT), self._xy(lm, NOSE_TIP)
        )
        f.landmarks = lm
        return f
