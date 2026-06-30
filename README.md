# Virtual Keyboard on Air (Python, OpenCV, MediaPipe)

This app lets you type in the air using your hand. It tracks your hand landmarks with MediaPipe, shows a virtual keyboard overlay with OpenCV, detects a pinch (index finger + thumb) as a click, and types via pyautogui. A second window shows the typed text buffer.

## Requirements

- Python 3.9+
- Webcam
- Windows/macOS/Linux (tested on Windows)

Install dependencies:

```bash
pip install -r requirements.txt
```

If MediaPipe fails on your platform/Python version, try a newer Python 3.10/3.11 and update pip/setuptools:

```bash
python -m pip install --upgrade pip setuptools wheel
```

## Run

```bash
python virtual_keyboard.py
```

- Press `q` to quit.

## How It Works

- Camera window shows your mirrored webcam feed and a virtual keyboard.
- Move your index fingertip over a key to hover it.
- Pinch gesture (index fingertip close to thumb tip) performs a click and types the key (with a short cooldown to prevent repeats).
- Special keys: `Space`, `Backspace`, `Enter`, `Clear`.
- The "Typed Text" window displays the accumulated text.

## Tips & Troubleshooting

- If `pyautogui` doesn 2t type: some environments block simulated keypresses; try running the console as admin (Windows) or focus a text field.
- Lighting: ensure good, even lighting for more stable hand detection.
- Distance threshold: adjust `PINCH_DISTANCE_THRESHOLD` in `virtual_keyboard.py` if clicks trigger too easily or not at all.
- Performance: lower camera resolution or close other apps; you can tune MediaPipe confidences in the code.
- Multi-monitor setups: the OS keypress goes to the active/focused window.

## Controls and Config

Adjust in `virtual_keyboard.py`:
- `CAMERA_INDEX`: select a different camera (0, 1, ...).
- `FRAME_WIDTH`/`FRAME_HEIGHT`: change camera resolution.
- Keyboard layout: `KEY_ROWS` and `SPECIAL_KEY_SIZE`.
- Gesture: `PINCH_DISTANCE_THRESHOLD` and `CLICK_COOLDOWN_SEC`.

## License

MIT
