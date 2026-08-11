"""
calibration.py

A short guided calibration that learns this person's own numbers, because
face shape, camera and seating distance all change the raw values.

Steps:
    1. Look CENTER   (both eyes open)
    2. Look LEFT     (both eyes open)
    3. Look RIGHT    (both eyes open)
    4. Blink normally

From those samples it stores, for the combined gaze and for each eye on its
own, the center / left / right gaze values, plus an open and closed EAR
baseline per eye. Storing per eye values is what lets steering keep working
when one eye is deliberately closed.

Result is a Calibration object with ready to use thresholds, plus optional
save and load to a small json file.
"""

import json
import time

import cv2
import numpy as np


class Calibration:
    def __init__(self):
        # Combined gaze (both eyes open).
        self.comb_center = 0.5
        self.comb_left = 0.35
        self.comb_right = 0.65
        # Right eye only.
        self.r_center = 0.5
        self.r_left = 0.35
        self.r_right = 0.65
        # Left eye only.
        self.l_center = 0.5
        self.l_left = 0.35
        self.l_right = 0.65
        # Eye closure thresholds with a hysteresis band.
        self.r_low = 0.18
        self.r_high = 0.24
        self.l_low = 0.18
        self.l_high = 0.24

    def to_dict(self):
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d):
        c = cls()
        c.__dict__.update(d)
        return c

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


def _ear_band(open_vals, closed_vals, close_frac, hyst):
    """Turn open and closed EAR samples into a low / high hysteresis band."""
    if open_vals:
        open_v = float(np.median(open_vals))
    else:
        open_v = 0.3
    if closed_vals:
        closed_v = float(np.min(closed_vals))
    else:
        closed_v = open_v * 0.4

    band = open_v - closed_v
    if band <= 1e-4:
        mid = open_v * 0.6
        return mid * 0.95, mid * 1.05
    low = closed_v + band * (close_frac - hyst)
    high = closed_v + band * (close_frac + hyst)
    return low, high


def _draw_step(frame, title, instruction, progress, waiting):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "EYE CONTROL CALIBRATION", (20, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, title, (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    note = "get ready..." if waiting else instruction
    cv2.putText(frame, note, (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)

    # Progress bar.
    bx, by, bw, bh = 20, 132, w - 40, 20
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (90, 90, 90), 2)
    fill = int(bw * max(0.0, min(1.0, progress)))
    cv2.rectangle(frame, (bx, by), (bx + fill, by + bh), (0, 220, 120), -1)
    cv2.putText(frame, "ESC to cancel", (20, by + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


def _collect(cap, tracker, mirror, window, title, instruction,
             collect_fn, duration=2.0, ready=0.8):
    """Show one calibration step and gather samples via collect_fn(features)."""
    start = time.perf_counter()
    end = start + ready + duration
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        if mirror:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        feats = tracker.process(rgb)

        now = time.perf_counter()
        waiting = now < start + ready
        if feats.face_found and not waiting:
            collect_fn(feats)

        elapsed = now - (start + ready)
        progress = 0.0 if waiting else elapsed / duration
        shown = frame.copy()
        if not feats.face_found:
            cv2.putText(shown, "FACE NOT DETECTED", (20, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        _draw_step(shown, title, instruction, progress, waiting)
        cv2.imshow(window, shown)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            return False
        if now >= end:
            return True


def run_calibration(cap, tracker, window, mirror, close_frac, hyst):
    """Run the full flow. Returns a Calibration, or None if cancelled."""
    center_c, left_c, right_c = [], [], []
    center_r, left_r, right_r = [], [], []
    center_l, left_l, right_l = [], [], []
    open_r, open_l = [], []
    closed_r, closed_l = [], []

    def combined(feats):
        if feats.right_ratio is not None and feats.left_ratio is not None:
            return (feats.right_ratio + feats.left_ratio) / 2.0
        return feats.right_ratio if feats.right_ratio is not None else feats.left_ratio

    def on_center(f):
        center_c.append(combined(f))
        center_r.append(f.right_ratio)
        center_l.append(f.left_ratio)
        open_r.append(f.right_ear)
        open_l.append(f.left_ear)

    def on_left(f):
        left_c.append(combined(f))
        left_r.append(f.right_ratio)
        left_l.append(f.left_ratio)

    def on_right(f):
        right_c.append(combined(f))
        right_r.append(f.right_ratio)
        right_l.append(f.left_ratio)

    def on_blink(f):
        closed_r.append(f.right_ear)
        closed_l.append(f.left_ear)

    steps = [
        ("STEP 1 of 4", "Look at the CENTER of your screen", on_center),
        ("STEP 2 of 4", "Look to the LEFT (eyes only, keep head steady)", on_left),
        ("STEP 3 of 4", "Look to the RIGHT (eyes only, keep head steady)", on_right),
        ("STEP 4 of 4", "Blink normally a few times", on_blink),
    ]
    for title, instruction, fn in steps:
        ok = _collect(cap, tracker, mirror, window, title, instruction, fn)
        if not ok:
            return None

    def mean(vals, fallback):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else fallback

    c = Calibration()
    c.comb_center = mean(center_c, 0.5)
    c.comb_left = mean(left_c, 0.35)
    c.comb_right = mean(right_c, 0.65)
    c.r_center = mean(center_r, 0.5)
    c.r_left = mean(left_r, 0.35)
    c.r_right = mean(right_r, 0.65)
    c.l_center = mean(center_l, 0.5)
    c.l_left = mean(left_l, 0.35)
    c.l_right = mean(right_l, 0.65)

    c.r_low, c.r_high = _ear_band(open_r, closed_r, close_frac, hyst)
    c.l_low, c.l_high = _ear_band(open_l, closed_l, close_frac, hyst)

    # Confirmation screen.
    ok2, frame = cap.read()
    if ok2:
        if mirror:
            frame = cv2.flip(frame, 1)
        _draw_step(frame, "CALIBRATION COMPLETE", "starting control...", 1.0, False)
        cv2.imshow(window, frame)
        cv2.waitKey(700)

    return c
