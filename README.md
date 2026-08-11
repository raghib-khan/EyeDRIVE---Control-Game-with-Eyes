# Eye Game Controller

Control an existing PC game with your laptop webcam and your eyes. This
program watches your face, works out your horizontal gaze and whether each
eye is open or closed, and turns that into real keyboard presses. It sends
those presses to whatever window has focus, so it drives a game you already
own without touching the game itself.

It does not contain a game and it does not simulate one. It is only the
webcam to keyboard bridge.

## What the controls do

| Eye action | Result |
| --- | --- |
| Both eyes open, look LEFT | hold LEFT key |
| Both eyes open, look RIGHT | hold RIGHT key |
| Both eyes open, look CENTER | send nothing |
| Right eye closed for 1.5 s | hold ACCELERATE, until the eye opens |
| Left eye closed for 1.0 s | hold BRAKE, until the eye opens |

Steering and the accelerate/brake system are independent, so combinations
work at the same time:

* Right eye closed + look left => accelerate + left
* Right eye closed + look right => accelerate + right
* Left eye closed + look left => brake + left
* Left eye closed + look right => brake + right

Normal quick blinking does nothing, because acceleration and braking only
trigger after the eye stays closed past a time threshold.

## Requirements

* Python 3.9 to 3.12 (3.11 recommended)
* A working webcam
* Packages in `requirements.txt`

## Install

```
pip install -r requirements.txt
```

If you only want the core packages:

```
pip install opencv-python mediapipe "numpy<2.0" pyautogui
```

The `keyboard` package is optional. It adds a global stop hotkey that works
even while the game holds focus. On Linux it usually needs sudo.

## Run

```
python eye_control.py
```

Then:

1. The webcam window opens and calibration starts.
2. Follow the four calibration prompts.
3. The control window appears.
4. Launch your game and click into it so it holds keyboard focus.
5. Look left and right to steer. Close an eye to accelerate or brake.

## How calibration works

Calibration runs once at start and learns your own numbers, since face shape,
camera and seating distance all shift the raw values. You will see four
steps, each with a progress bar:

1. Look CENTER
2. Look LEFT
3. Look RIGHT
4. Blink normally

From these it stores your center, left and right gaze values (for both eyes
together and for each eye on its own) and an open and closed baseline for
each eyelid. Press ESC during calibration to cancel.

The result is saved to `calibration.json`. To reuse it and skip calibration
next time, set `USE_SAVED_CALIBRATION = True` at the top of `eye_control.py`.

## Configuring keyboard keys

Open `eye_control.py` and edit the CONFIG block near the top:

```python
LEFT_KEY = "left"
RIGHT_KEY = "right"
ACCELERATE_KEY = "up"
BRAKE_KEY = "down"
```

For WASD games:

```python
LEFT_KEY = "a"
RIGHT_KEY = "d"
ACCELERATE_KEY = "w"
BRAKE_KEY = "s"
```

Use any key name that PyAutoGUI understands, for example `space`, `shift`,
`ctrl`, `enter`, or a single letter.

## How key state management works

The program never presses a key every frame. It keeps a logical intent
(`steering`, `accelerating`, `braking`) and a record of which keys are truly
held. Each frame it compares the two and only sends a key down or key up
when something actually changed. So:

* If LEFT is already held, it is not pressed again.
* When gaze goes from LEFT to CENTER, LEFT is released.
* When gaze goes from LEFT to RIGHT, LEFT is released first, then RIGHT is held.
* Accelerate and brake are handled separately, so steering never disturbs them.

On exit, on ESC, on Ctrl+C, on a crash, and if the face disappears, every
held key is released. This prevents a stuck key.

## Adjusting gaze thresholds

In the CONFIG block:

* `GAZE_DEADZONE` (default 0.35). How far your eyes must move from center
  before a direction registers. Raise it if steering triggers too easily.
  Lower it if steering feels unresponsive.
* `GAZE_SMOOTHING` (default 0.4). Lower is smoother but slower to react.
* `GAZE_CONFIRM_FRAMES` (default 3). How many frames a new direction must
  hold before it switches. Raise it if steering flickers.

## Adjusting eye closure thresholds

* `RIGHT_EYE_ACCEL_DELAY` (default 1.5 s)
* `LEFT_EYE_BRAKE_DELAY` (default 1.0 s)
* `EAR_CLOSE_FRAC` (default 0.5). Where the closed line sits between your
  open and closed eyelid values. Raise it if closes are missed. Lower it if
  it thinks an open eye is closed.
* `EAR_HYST` (default 0.12). Width of the open/closed buffer that stops
  flutter. Raise it if the eye state jitters.

## Connecting to your existing game

The program works purely by sending key presses to the focused window, so it
needs no access to the game. The workflow is:

1. Run `python eye_control.py` and calibrate.
2. Launch your game.
3. Click into the game so it has keyboard focus.
4. Your eye actions now reach the game as key presses.

If the game runs with DirectX and ignores the presses, install
`pydirectinput` and swap the two lines in `controller.py` that call
`pyautogui.keyDown` and `pyautogui.keyUp` for `pydirectinput.keyDown` and
`pydirectinput.keyUp`. Some games only accept that lower level input.

## Debug mode and control mode

At the top of `eye_control.py`:

* `DEBUG_MODE = True` shows the full overlay: face status, each eye state,
  gaze, closure timers, steering, accelerate, brake, FPS, and eye landmarks.
  Use this first to confirm detection before you play.
* `DEBUG_MODE = False` shows a minimal status bar so the window stays out of
  your way while playing.

## Stopping safely

Any of these stop the program and release every key:

* Press ESC while the Eye Control window is focused.
* Press ESC anywhere, if the optional `keyboard` package is installed.
* Press Ctrl+C in the terminal. This always works regardless of focus.

## Troubleshooting the webcam

* Camera does not open: try `CAMERA_INDEX = 1` or `2`, and close other apps
  that may hold the camera (video calls, other capture tools).
* Face not detected: improve lighting so your face is evenly lit and not
  backlit by a window behind you. Sit 50 to 80 cm away with your whole face
  in view.
* Left and right eyes feel reversed: set `SWAP_EYES = True`.
* Steering direction feels reversed: recalibrate and make sure you actually
  look left during the LEFT step and right during the RIGHT step.
* Low frame rate: lower `FRAME_WIDTH` and `FRAME_HEIGHT`, close other heavy
  apps, or set `DEBUG_MODE = False`.

## Files

```
EyeGameController/
    eye_control.py     main loop, config, control logic, debug overlay
    eye_tracker.py     MediaPipe face and eye features
    controller.py      keyboard key state management
    calibration.py     guided calibration and thresholds
    requirements.txt
    README.md
```
