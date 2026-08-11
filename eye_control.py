"""
eye_control.py

Runs the whole thing:

    webcam  ->  face and eye detection  ->  gaze and eye state
            ->  control logic  ->  keyboard events  ->  your existing game

This program does not touch your game. It only sends key presses. Launch it,
calibrate, then click into your game so it holds keyboard focus.

Edit the CONFIG block below to match your game keys and to tune behaviour.
"""

import time
import sys

import cv2
import numpy as np

from eye_tracker import (
    EyeTracker, EYE_A_EAR, EYE_B_EAR, IRIS_A_RANGE, IRIS_B_RANGE,
)
from controller import KeyController
from calibration import Calibration, run_calibration

# Optional global kill switch that works even while the game holds focus.
# If the keyboard module is not installed this is skipped automatically.
try:
    import keyboard as _kb
    HAVE_KB = True
except Exception:
    HAVE_KB = False


# ============================================================
# CONFIG  (edit these)
# ============================================================

# ---- Keyboard keys sent to your game ----
# Arrow key style:
LEFT_KEY = "left"
RIGHT_KEY = "right"
ACCELERATE_KEY = "up"
BRAKE_KEY = "down"
# WASD style (uncomment to use):
# LEFT_KEY = "a"
# RIGHT_KEY = "d"
# ACCELERATE_KEY = "w"
# BRAKE_KEY = "s"

# ---- Activation timing (seconds) ----
RIGHT_EYE_ACCEL_DELAY = 1.5   # right eye held closed this long turns accelerate on
LEFT_EYE_BRAKE_DELAY = 1.0    # left eye held closed this long turns brake on

# ---- Gaze / steering ----
GAZE_DEADZONE = 0.35     # 0..1 of the way from center to a side before it counts
GAZE_SMOOTHING = 0.4     # EMA weight for the newest frame (lower is smoother)
GAZE_CONFIRM_FRAMES = 3  # frames a new direction must persist before switching

# ---- Eye closure ----
EAR_CLOSE_FRAC = 0.5     # closed threshold, as a fraction between closed and open EAR
EAR_HYST = 0.12          # half width of the open/closed hysteresis band

# ---- Camera ----
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIRROR = True            # selfie view, feels natural
SWAP_EYES = False        # set True if left and right eye feel reversed

# ---- Mode ----
DEBUG_MODE = True        # True: full overlay. False: minimal window for playing.

# ---- Calibration persistence ----
CALIBRATION_FILE = "calibration.json"
USE_SAVED_CALIBRATION = False   # True skips calibration if the file exists

# ---- Kill switch ----
KILL_HOTKEY = "esc"      # global hotkey when the keyboard module is available

WINDOW = "Eye Control"


# ============================================================
# Small helpers
# ============================================================

def ema(prev, val, alpha=GAZE_SMOOTHING):
    if val is None:
        return prev
    return val if prev is None else alpha * val + (1 - alpha) * prev


def update_eye_state(is_open, ear, low, high):
    """Hysteresis: needs a clear cross to flip, so it will not flutter."""
    if ear is None:
        return is_open
    if is_open and ear < low:
        return False
    if (not is_open) and ear > high:
        return True
    return is_open


def _passed(v, center, target, deadzone):
    """True if v has moved from center toward target past the deadzone."""
    thr = center + deadzone * (target - center)
    if target >= center:
        return v >= thr
    return v <= thr


def classify(v, center, left, right, deadzone):
    if v is None:
        return "CENTER"
    left_hit = _passed(v, center, left, deadzone)
    right_hit = _passed(v, center, right, deadzone)
    if left_hit and not right_hit:
        return "LEFT"
    if right_hit and not left_hit:
        return "RIGHT"
    if left_hit and right_hit:
        return "LEFT" if abs(v - left) < abs(v - right) else "RIGHT"
    return "CENTER"


# ============================================================
# Debug drawing
# ============================================================

def draw_landmarks(frame, lm):
    h, w = frame.shape[:2]
    for idx in EYE_A_EAR + EYE_B_EAR:
        x, y = int(lm[idx].x * w), int(lm[idx].y * h)
        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
    for rng, col in ((IRIS_A_RANGE, (0, 200, 255)), (IRIS_B_RANGE, (0, 200, 255))):
        xs = [lm[i].x for i in rng]
        ys = [lm[i].y for i in rng]
        cx, cy = int(np.mean(xs) * w), int(np.mean(ys) * h)
        cv2.circle(frame, (cx, cy), 3, col, -1)


def draw_overlay(frame, info, fps, minimal=False):
    h, w = frame.shape[:2]
    if minimal:
        bar = "GAZE %s | ACC %s | BRK %s | ESC or Ctrl+C to stop" % (
            info["gaze"], "ON" if info["accel"] else "off",
            "ON" if info["brake"] else "off")
        cv2.rectangle(frame, (0, h - 26), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, bar, (10, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return

    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (300, h), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)

    lines = [
        ("FACE DETECTED: %s" % ("YES" if info["face"] else "NO"),
         (0, 255, 0) if info["face"] else (0, 0, 255)),
        ("", (255, 255, 255)),
        ("LEFT EYE:  %s" % ("OPEN" if info["left_open"] else "CLOSED"),
         (0, 255, 0) if info["left_open"] else (0, 165, 255)),
        ("RIGHT EYE: %s" % ("OPEN" if info["right_open"] else "CLOSED"),
         (0, 255, 0) if info["right_open"] else (0, 165, 255)),
        ("", (255, 255, 255)),
        ("GAZE: %s" % info["gaze"], (0, 220, 255)),
        ("", (255, 255, 255)),
        ("LEFT EYE CLOSED:  %.2f s" % info["l_dur"], (230, 230, 230)),
        ("RIGHT EYE CLOSED: %.2f s" % info["r_dur"], (230, 230, 230)),
        ("", (255, 255, 255)),
        ("STEERING:   %s" % info["gaze"], (255, 255, 255)),
        ("ACCELERATE: %s" % ("ON" if info["accel"] else "OFF"),
         (0, 255, 0) if info["accel"] else (150, 150, 150)),
        ("BRAKE:      %s" % ("ON" if info["brake"] else "OFF"),
         (0, 255, 0) if info["brake"] else (150, 150, 150)),
        ("", (255, 255, 255)),
        ("FPS: %.0f" % fps, (180, 180, 180)),
        ("ESC or Ctrl+C to stop", (180, 180, 180)),
    ]
    y = 30
    for text, color in lines:
        if text:
            cv2.putText(frame, text, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 26

    if not info["face"]:
        cv2.putText(frame, "FACE NOT DETECTED - SAFE STATE", (320, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


# ============================================================
# Main
# ============================================================

def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


def main():
    cap = open_camera()
    if not cap.isOpened():
        print("ERROR: could not open the webcam at index %d." % CAMERA_INDEX)
        print("Try a different CAMERA_INDEX (0, 1, 2) or close other apps using the camera.")
        return

    tracker = EyeTracker(swap_eyes=SWAP_EYES)
    controller = KeyController(LEFT_KEY, RIGHT_KEY, ACCELERATE_KEY, BRAKE_KEY)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    # Calibration.
    calib = None
    if USE_SAVED_CALIBRATION:
        try:
            calib = Calibration.load(CALIBRATION_FILE)
            print("Loaded saved calibration.")
        except Exception:
            calib = None
    if calib is None:
        calib = run_calibration(cap, tracker, WINDOW, MIRROR, EAR_CLOSE_FRAC, EAR_HYST)
        if calib is None:
            print("Calibration cancelled. Exiting.")
            _shutdown(cap, tracker, controller)
            return
        try:
            calib.save(CALIBRATION_FILE)
        except Exception:
            pass

    # State.
    right_open = True
    left_open = True
    right_closed_start = None
    left_closed_start = None
    accelerating = False
    braking = False
    steering = "CENTER"
    ema_right = None
    ema_left = None
    gaze_candidate = "CENTER"
    gaze_candidate_count = 0
    r_dur = 0.0
    l_dur = 0.0

    last_t = time.perf_counter()
    fps = 0.0

    try:
        while True:
            if HAVE_KB:
                try:
                    if _kb.is_pressed(KILL_HOTKEY):
                        break
                except Exception:
                    pass

            ok, frame = cap.read()
            if not ok:
                controller.set_state("CENTER", False, False)
                controller.apply()
                time.sleep(0.05)
                continue
            if MIRROR:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            feats = tracker.process(rgb)

            now = time.perf_counter()

            if not feats.face_found:
                # Safe state and reset latches so a returning face does not
                # instantly trigger accelerate or brake.
                steering = "CENTER"
                accelerating = False
                braking = False
                right_closed_start = None
                left_closed_start = None
                r_dur = 0.0
                l_dur = 0.0
                controller.set_state("CENTER", False, False)
                controller.apply()
            else:
                right_open = update_eye_state(right_open, feats.right_ear,
                                              calib.r_low, calib.r_high)
                left_open = update_eye_state(left_open, feats.left_ear,
                                             calib.l_low, calib.l_high)

                # Accelerate: right eye closed continuously past the delay.
                if not right_open:
                    if right_closed_start is None:
                        right_closed_start = now
                    r_dur = now - right_closed_start
                    accelerating = r_dur >= RIGHT_EYE_ACCEL_DELAY
                else:
                    right_closed_start = None
                    r_dur = 0.0
                    accelerating = False

                # Brake: left eye closed continuously past the delay.
                if not left_open:
                    if left_closed_start is None:
                        left_closed_start = now
                    l_dur = now - left_closed_start
                    braking = l_dur >= LEFT_EYE_BRAKE_DELAY
                else:
                    left_closed_start = None
                    l_dur = 0.0
                    braking = False

                # Gaze smoothing per eye, updated only while that eye is open.
                if right_open and feats.right_ratio is not None:
                    ema_right = ema(ema_right, feats.right_ratio)
                if left_open and feats.left_ratio is not None:
                    ema_left = ema(ema_left, feats.left_ratio)

                # Pick the gaze source. One open eye still steers.
                if right_open and left_open and ema_right is not None and ema_left is not None:
                    v = (ema_right + ema_left) / 2.0
                    raw = classify(v, calib.comb_center, calib.comb_left,
                                   calib.comb_right, GAZE_DEADZONE)
                elif right_open and ema_right is not None:
                    raw = classify(ema_right, calib.r_center, calib.r_left,
                                   calib.r_right, GAZE_DEADZONE)
                elif left_open and ema_left is not None:
                    raw = classify(ema_left, calib.l_center, calib.l_left,
                                   calib.l_right, GAZE_DEADZONE)
                else:
                    raw = steering  # both eyes closed, hold last direction

                # Confirm frames before committing a change.
                if raw == steering:
                    gaze_candidate = raw
                    gaze_candidate_count = 0
                else:
                    if raw == gaze_candidate:
                        gaze_candidate_count += 1
                    else:
                        gaze_candidate = raw
                        gaze_candidate_count = 1
                    if gaze_candidate_count >= GAZE_CONFIRM_FRAMES:
                        steering = raw
                        gaze_candidate_count = 0

                controller.set_state(steering, accelerating, braking)
                controller.apply()

            # FPS.
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            # Draw.
            if feats.face_found and DEBUG_MODE and feats.landmarks is not None:
                draw_landmarks(frame, feats.landmarks)
            info = {
                "face": feats.face_found,
                "left_open": left_open,
                "right_open": right_open,
                "gaze": steering,
                "l_dur": l_dur,
                "r_dur": r_dur,
                "accel": accelerating,
                "brake": braking,
            }
            draw_overlay(frame, info, fps, minimal=not DEBUG_MODE)
            cv2.imshow(WINDOW, frame)

            if (cv2.waitKey(1) & 0xFF) == 27:  # ESC when this window is focused
                break

    except KeyboardInterrupt:
        pass
    finally:
        _shutdown(cap, tracker, controller)


def _shutdown(cap, tracker, controller):
    try:
        controller.release_all()
    except Exception:
        pass
    try:
        tracker.close()
    except Exception:
        pass
    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()
    print("Stopped. All keys released.")


if __name__ == "__main__":
    main()
