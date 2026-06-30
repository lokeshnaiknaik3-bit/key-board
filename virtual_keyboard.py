import time
import math
from typing import List, Tuple, Optional

import cv2
import numpy as np

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError as e:
    raise SystemExit("Mediapipe is required for finger tracking. Install with: py -3.10 -m pip install mediapipe==0.10.11") from e

try:
    import pyautogui
except ImportError as e:
    raise SystemExit("pyautogui is required. Install with: pip install pyautogui") from e


# ------------ Configuration ------------
WINDOW_TITLE_CAMERA = "Virtual Keyboard - Camera"
WINDOW_TITLE_TYPED = "Typed Text"

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Keyboard layout configuration
KEY_ROWS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),
    ["Space", "Backspace", "Enter", "Clear"],
]

ROW_START_X = [50, 100, 180, 50]  # small horizontal offset per row for a natural stagger
ROW_START_Y = [100, 200, 300, 420]
KEY_SIZE = (90, 70)  # width, height for letter keys
SPECIAL_KEY_SIZE = {
    "Space": (KEY_SIZE[0] * 5, KEY_SIZE[1]),
    "Backspace": (KEY_SIZE[0] * 2, KEY_SIZE[1]),
    "Enter": (KEY_SIZE[0] * 2, KEY_SIZE[1]),
    "Clear": (KEY_SIZE[0] * 2, KEY_SIZE[1]),
}
KEY_X_GAP = 10
KEY_Y_GAP = 18

# Gesture and debounce
PINCH_DISTANCE_THRESHOLD = 15  # pixels, require near-contact to click
PINCH_RELEASE_THRESHOLD = 60   # pixels, must separate well beyond this to re-arm
PINCH_HOLD_FRAMES = 4          # consecutive frames required to confirm pinch
HOVER_HOLD_FRAMES = 2          # require stable hover before allowing click
CLICK_COOLDOWN_SEC = 0.35

# Drawing styles
KEY_COLOR = (60, 60, 60)
KEY_HOVER_COLOR = (80, 140, 220)
KEY_CLICK_COLOR = (40, 200, 100)
KEY_TEXT_COLOR = (255, 255, 255)

INDEX_TIP_ID = 8
THUMB_TIP_ID = 4


# ------------- Fallback (no Mediapipe) config -------------
# When Mediapipe isn't available, we track two colored markers (index=red, thumb=blue)
# shown to the camera using HSV thresholds.
FALLBACK_USE_HSV = True  # only used if HAS_MEDIAPIPE is False

# Red spans low and high hue ranges; define two ranges and OR them
HSV_RED_RANGES = [
    ((0, 120, 70), (10, 255, 255)),
    ((170, 120, 70), (180, 255, 255)),
]
# Blue single range
HSV_BLUE_RANGE = ((100, 120, 70), (130, 255, 255))

FALLBACK_MIN_CONTOUR_AREA = 150

# Optional debug tuner for HSV thresholds (used only when HAS_MEDIAPIPE=False)
HSV_TUNER_ENABLED = False
HSV_TUNER_WINDOW = "HSV Tuner"


class Key:
    def __init__(self, label: str, rect: Tuple[int, int, int, int]):
        self.label = label
        self.x, self.y, self.w, self.h = rect

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


def build_keyboard_layout() -> List[Key]:
    keys: List[Key] = []
    for row_index, row in enumerate(KEY_ROWS):
        cursor_x = ROW_START_X[row_index]
        cursor_y = ROW_START_Y[row_index]
        for label in row:
            if label in SPECIAL_KEY_SIZE:
                w, h = SPECIAL_KEY_SIZE[label]
            else:
                w, h = KEY_SIZE
            keys.append(Key(label, (cursor_x, cursor_y, w, h)))
            cursor_x += w + KEY_X_GAP
    return keys


def draw_keyboard(frame: np.ndarray, keys: List[Key], hover_index: Optional[int], clicked_index: Optional[int]) -> None:
    for i, key in enumerate(keys):
        color = KEY_COLOR
        if i == clicked_index:
            color = KEY_CLICK_COLOR
        elif i == hover_index:
            color = KEY_HOVER_COLOR

        cv2.rectangle(frame, (key.x, key.y), (key.x + key.w, key.y + key.h), color, thickness=-1)
        cv2.rectangle(frame, (key.x, key.y), (key.x + key.w, key.y + key.h), (20, 20, 20), thickness=2)

        # Text centering
        label = key.label
        font_scale = 0.8 if len(label) <= 5 else 0.7
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        tx = key.x + (key.w - tw) // 2
        ty = key.y + (key.h + th) // 2
        cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, KEY_TEXT_COLOR, 2, cv2.LINE_AA)


def measure_distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return math.hypot(dx, dy)


def _find_marker_center(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours:
        if cv2.contourArea(cnt) < FALLBACK_MIN_CONTOUR_AREA:
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy)
    return None


def detect_points_fallback(frame_bgr: np.ndarray) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Optional tuner UI
    if HSV_TUNER_ENABLED:
        # Create window and trackbars once
        if not hasattr(detect_points_fallback, "_tuner_initialized"):
            cv2.namedWindow(HSV_TUNER_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(HSV_TUNER_WINDOW, 480, 360)
            # Red range 1
            cv2.createTrackbar("R1_HL", HSV_TUNER_WINDOW, HSV_RED_RANGES[0][0][0], 180, lambda v: None)
            cv2.createTrackbar("R1_HU", HSV_TUNER_WINDOW, HSV_RED_RANGES[0][1][0], 180, lambda v: None)
            cv2.createTrackbar("R1_SL", HSV_TUNER_WINDOW, HSV_RED_RANGES[0][0][1], 255, lambda v: None)
            cv2.createTrackbar("R1_SU", HSV_TUNER_WINDOW, HSV_RED_RANGES[0][1][1], 255, lambda v: None)
            cv2.createTrackbar("R1_VL", HSV_TUNER_WINDOW, HSV_RED_RANGES[0][0][2], 255, lambda v: None)
            cv2.createTrackbar("R1_VU", HSV_TUNER_WINDOW, HSV_RED_RANGES[0][1][2], 255, lambda v: None)
            # Red range 2
            cv2.createTrackbar("R2_HL", HSV_TUNER_WINDOW, HSV_RED_RANGES[1][0][0], 180, lambda v: None)
            cv2.createTrackbar("R2_HU", HSV_TUNER_WINDOW, HSV_RED_RANGES[1][1][0], 180, lambda v: None)
            cv2.createTrackbar("R2_SL", HSV_TUNER_WINDOW, HSV_RED_RANGES[1][0][1], 255, lambda v: None)
            cv2.createTrackbar("R2_SU", HSV_TUNER_WINDOW, HSV_RED_RANGES[1][1][1], 255, lambda v: None)
            cv2.createTrackbar("R2_VL", HSV_TUNER_WINDOW, HSV_RED_RANGES[1][0][2], 255, lambda v: None)
            cv2.createTrackbar("R2_VU", HSV_TUNER_WINDOW, HSV_RED_RANGES[1][1][2], 255, lambda v: None)
            # Blue range
            cv2.createTrackbar("B_HL", HSV_TUNER_WINDOW, HSV_BLUE_RANGE[0][0], 180, lambda v: None)
            cv2.createTrackbar("B_HU", HSV_TUNER_WINDOW, HSV_BLUE_RANGE[1][0], 180, lambda v: None)
            cv2.createTrackbar("B_SL", HSV_TUNER_WINDOW, HSV_BLUE_RANGE[0][1], 255, lambda v: None)
            cv2.createTrackbar("B_SU", HSV_TUNER_WINDOW, HSV_BLUE_RANGE[1][1], 255, lambda v: None)
            cv2.createTrackbar("B_VL", HSV_TUNER_WINDOW, HSV_BLUE_RANGE[0][2], 255, lambda v: None)
            cv2.createTrackbar("B_VU", HSV_TUNER_WINDOW, HSV_BLUE_RANGE[1][2], 255, lambda v: None)
            setattr(detect_points_fallback, "_tuner_initialized", True)

        # Read trackbars
        r1_hl = cv2.getTrackbarPos("R1_HL", HSV_TUNER_WINDOW)
        r1_hu = cv2.getTrackbarPos("R1_HU", HSV_TUNER_WINDOW)
        r1_sl = cv2.getTrackbarPos("R1_SL", HSV_TUNER_WINDOW)
        r1_su = cv2.getTrackbarPos("R1_SU", HSV_TUNER_WINDOW)
        r1_vl = cv2.getTrackbarPos("R1_VL", HSV_TUNER_WINDOW)
        r1_vu = cv2.getTrackbarPos("R1_VU", HSV_TUNER_WINDOW)

        r2_hl = cv2.getTrackbarPos("R2_HL", HSV_TUNER_WINDOW)
        r2_hu = cv2.getTrackbarPos("R2_HU", HSV_TUNER_WINDOW)
        r2_sl = cv2.getTrackbarPos("R2_SL", HSV_TUNER_WINDOW)
        r2_su = cv2.getTrackbarPos("R2_SU", HSV_TUNER_WINDOW)
        r2_vl = cv2.getTrackbarPos("R2_VL", HSV_TUNER_WINDOW)
        r2_vu = cv2.getTrackbarPos("R2_VU", HSV_TUNER_WINDOW)

        b_hl = cv2.getTrackbarPos("B_HL", HSV_TUNER_WINDOW)
        b_hu = cv2.getTrackbarPos("B_HU", HSV_TUNER_WINDOW)
        b_sl = cv2.getTrackbarPos("B_SL", HSV_TUNER_WINDOW)
        b_su = cv2.getTrackbarPos("B_SU", HSV_TUNER_WINDOW)
        b_vl = cv2.getTrackbarPos("B_VL", HSV_TUNER_WINDOW)
        b_vu = cv2.getTrackbarPos("B_VU", HSV_TUNER_WINDOW)

        red_ranges = [((r1_hl, r1_sl, r1_vl), (r1_hu, r1_su, r1_vu)), ((r2_hl, r2_sl, r2_vl), (r2_hu, r2_su, r2_vu))]
        blue_range = ((b_hl, b_sl, b_vl), (b_hu, b_su, b_vu))
    else:
        red_ranges = HSV_RED_RANGES
        blue_range = HSV_BLUE_RANGE

    # Red mask (two hue bands)
    red_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in red_ranges:
        red_mask = cv2.bitwise_or(red_mask, cv2.inRange(hsv, np.array(lower), np.array(upper)))
    red_mask = cv2.medianBlur(red_mask, 5)

    # Blue mask
    lb, ub = blue_range
    blue_mask = cv2.inRange(hsv, np.array(lb), np.array(ub))
    blue_mask = cv2.medianBlur(blue_mask, 5)

    index_point = _find_marker_center(red_mask)
    thumb_point = _find_marker_center(blue_mask)

    if HSV_TUNER_ENABLED:
        # Show mask previews for tuning
        preview = np.hstack([
            cv2.cvtColor(red_mask, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(blue_mask, cv2.COLOR_GRAY2BGR),
        ])
        cv2.imshow(HSV_TUNER_WINDOW, preview)

    return index_point, thumb_point


def simulate_keypress(label: str) -> None:
    if label == "Space":
        pyautogui.press("space")
    elif label == "Backspace":
        pyautogui.press("backspace")
    elif label == "Enter":
        pyautogui.press("enter")
    elif label == "Clear":
        # No OS-level event for clearing a custom buffer; handled in app only
        pass
    else:
        pyautogui.typewrite(label)


def update_typed_text(typed: str, label: str) -> str:
    if label == "Space":
        return typed + " "
    if label == "Backspace":
        return typed[:-1]
    if label == "Enter":
        return typed + "\n"
    if label == "Clear":
        return ""
    return typed + label


def draw_typed_window(text: str, width: int = 800, height: int = 300) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 20)

    x, y = 30, 50
    line_height = 36
    max_width = width - 60
    words = text.replace("\n", " \n ").split(" ")
    line = ""

    for word in words:
        if word == "\n":
            cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
            y += line_height
            line = ""
            continue
        test_line = (line + " " + word).strip()
        (tw, _), _ = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        if tw > max_width and line:
            cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
            y += line_height
            line = word
        else:
            line = test_line

    if line:
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (20, 20), (width - 20, height - 20), (80, 80, 80), 2)
    cv2.putText(canvas, "Typed Text", (28, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    keys = build_keyboard_layout()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise SystemExit("Could not open webcam. Check CAMERA_INDEX.")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_draw = mp.solutions.drawing_utils

    last_click_time = 0.0
    last_clicked_key_index: Optional[int] = None
    pinch_armed = True  # only allows a click when True; disarmed after click until release
    pinch_hold_count = 0
    typed_text = ""

    prev_time = time.time()

    cv2.namedWindow(WINDOW_TITLE_CAMERA)
    cv2.namedWindow(WINDOW_TITLE_TYPED)

    hover_stable_index: Optional[int] = None
    hover_hold_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            hover_index: Optional[int] = None
            clicked_index: Optional[int] = None
            index_point: Optional[Tuple[int, int]] = None
            thumb_point: Optional[Tuple[int, int]] = None
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                h, w, _ = frame.shape
                lm = hand_landmarks.landmark

                ix = int(lm[INDEX_TIP_ID].x * w)
                iy = int(lm[INDEX_TIP_ID].y * h)
                tx = int(lm[THUMB_TIP_ID].x * w)
                ty = int(lm[THUMB_TIP_ID].y * h)
                index_point = (ix, iy)
                thumb_point = (tx, ty)

                # Hover detection
                for i, key in enumerate(keys):
                    if key.contains(ix, iy):
                        hover_index = i
                        break

                # Track stable hover over the same key for HOVER_HOLD_FRAMES
                if hover_index is not None:
                    if hover_stable_index == hover_index:
                        hover_hold_count += 1
                    else:
                        hover_stable_index = hover_index
                        hover_hold_count = 1
                else:
                    hover_stable_index = None
                    hover_hold_count = 0

                # Click gesture: pinch
                if index_point and thumb_point:
                    dist = measure_distance(index_point, thumb_point)
                    now = time.time()

                    # Re-arm when fingers are clearly apart
                    if dist > PINCH_RELEASE_THRESHOLD:
                        pinch_armed = True
                        pinch_hold_count = 0

                    # If hovering a key, evaluate pinch-click
                    if hover_index is not None and hover_stable_index == hover_index and hover_hold_count >= HOVER_HOLD_FRAMES:
                        if dist < PINCH_DISTANCE_THRESHOLD:
                            pinch_hold_count += 1
                            if pinch_armed and pinch_hold_count >= PINCH_HOLD_FRAMES and (now - last_click_time) > CLICK_COOLDOWN_SEC:
                                clicked_index = hover_index
                                label = keys[clicked_index].label

                                typed_text = update_typed_text(typed_text, label)
                                simulate_keypress(label)

                                last_click_time = now
                                last_clicked_key_index = clicked_index
                                pinch_armed = False  # disarm until release
                        else:
                            # not pinched; reset hold count
                            pinch_hold_count = 0

                # Draw landmarks (optional)
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Draw keyboard overlay
            draw_keyboard(frame, keys, hover_index, last_clicked_key_index)

            # Visualize detected points
            if index_point is not None:
                cv2.circle(frame, index_point, 10, (0, 255, 255), -1)  # yellow
            if thumb_point is not None:
                cv2.circle(frame, thumb_point, 10, (255, 255, 0), -1)  # cyan

            # FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow(WINDOW_TITLE_CAMERA, frame)

            typed_canvas = draw_typed_window(typed_text)
            cv2.imshow(WINDOW_TITLE_TYPED, typed_canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


