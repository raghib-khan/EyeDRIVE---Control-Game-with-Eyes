"""
controller.py

Central key state management.

The rest of the program only ever sets a logical intent:

    steering      = "LEFT" | "CENTER" | "RIGHT"
    accelerating  = True | False
    braking       = True | False

This module turns that intent into real key down / key up events, and it
only sends an event when a key actually needs to change. A key that is
already held is never pressed again, and a key that is already released is
never released again. That is what keeps the game from receiving a storm of
repeated presses every frame.
"""

import atexit

import pyautogui

# No artificial delay between pyautogui calls. We manage timing ourselves.
pyautogui.PAUSE = 0
# Leave the mouse corner failsafe on. We never move the mouse, so it will
# not fire on its own, but it stays available as one more manual stop.
pyautogui.FAILSAFE = True


class KeyController:
    def __init__(self, left_key, right_key, accel_key, brake_key):
        self.left_key = left_key
        self.right_key = right_key
        self.accel_key = accel_key
        self.brake_key = brake_key

        # Logical intent.
        self.steering = "CENTER"
        self.accelerating = False
        self.braking = False

        # Set of keys physically held down right now.
        self._held = set()

        # Guarantee release if the process exits by any path.
        atexit.register(self.release_all)

    def _press(self, key):
        if key not in self._held:
            pyautogui.keyDown(key)
            self._held.add(key)

    def _release(self, key):
        if key in self._held:
            pyautogui.keyUp(key)
            self._held.discard(key)

    def set_state(self, steering, accelerating, braking):
        self.steering = steering
        self.accelerating = accelerating
        self.braking = braking

    def apply(self):
        """Push the current logical intent onto the real keyboard."""
        # Steering. Left and right are mutually exclusive. Center holds
        # neither. This block never touches accelerate or brake, so the two
        # systems stay independent.
        if self.steering == "LEFT":
            self._release(self.right_key)
            self._press(self.left_key)
        elif self.steering == "RIGHT":
            self._release(self.left_key)
            self._press(self.right_key)
        else:  # CENTER
            self._release(self.left_key)
            self._release(self.right_key)

        # Accelerate.
        if self.accelerating:
            self._press(self.accel_key)
        else:
            self._release(self.accel_key)

        # Brake.
        if self.braking:
            self._press(self.brake_key)
        else:
            self._release(self.brake_key)

    def release_all(self):
        """Release every held key. Safe to call many times."""
        for key in list(self._held):
            try:
                pyautogui.keyUp(key)
            except Exception:
                pass
            self._held.discard(key)
