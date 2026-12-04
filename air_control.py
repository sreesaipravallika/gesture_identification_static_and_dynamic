import ctypes
import math
import os
import threading
import time
import urllib.request
from collections import deque

import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------------- settings you can tune ----------------
BOX_W = 0.65                        # share of camera width that maps to the full screen
BOX_CY = 0.5                        # vertical centre of that box (0 = top, 1 = bottom)
SMOOTHING_LEVELS = [                # cursor smoothing, one pair per level: (steadiness when still, lag removal when fast)
    (1.0, 0.01), (1.5, 0.02), (2.5, 0.04), (4.0, 0.07), (6.0, 0.10), (10.0, 0.15),
]                                   # level 1 = smoothest (most lag) ... level 6 = fastest (most shake)
SMOOTHING_START = 3                 # level to start with (1 to 6). Press [ or ] while running to change it.
STABLE_FRAMES = 2                   # frames a pose must hold before the mode changes
PINCH_ON, PINCH_OFF = 0.25, 0.35    # pinch start / release (relative to palm size)
DRAG_HOLD = 0.5                     # seconds of holding a pinch before a drag starts
SCROLL_NATURAL = True               # True: hand down = page moves down (like a phone/touchpad)
                                    # False: hand down = scroll down (like a mouse wheel)
SCROLL_GAIN = 2500
SCROLL_DEADZONE = 0.004
SWIPE_WINDOW = 0.35                 # seconds of motion we look at
SWIPE_DIST = 0.25                   # hand must travel this fraction of the frame
COOLDOWN = 1.0                      # seconds to wait after a swipe
START_MODE = "STATIC"               # "STATIC"  = only identify your gesture, the mouse is never touched
                                    # "DYNAMIC" = full air control (cursor, click, drag, scroll, swipe)
STATIC_CONF = 0.3                   # static mode: how sure MediaPipe must be that a hand is there (lower = finds tilted hands more easily)
MODEL_MIN_SCORE = 0.5               # static mode: below this, the pretrained model's answer is ignored and our finger rules name the pose
EXT_RATIO = 1.1                     # static mode: a finger is UP if its tip is this many times farther from the wrist than its middle joint (3D)
# --------------------------------------------------------

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0
SCREEN_W, SCREEN_H = pyautogui.size()

try:
    _set_pos = ctypes.windll.user32.SetCursorPos   # fast cursor move on Windows
except Exception:
    _set_pos = None


def set_cursor(x, y):
    if _set_pos:
        _set_pos(int(x), int(y))
    else:
        pyautogui.moveTo(int(x), int(y))


def ensure_model(path, url):
    """Download a model file the first time it is needed."""
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


HAND_MODEL = ensure_model(
    "hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
GESTURE_MODEL = ensure_model(
    "gesture_recognizer.task",
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task")

# dynamic mode: finds the hand points, our own rules do the rest
detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,      # tracks the hand = faster
        num_hands=1,
    )
)

# static mode: Google's pretrained model names the gesture (only one of the two runs per frame)
recognizer = vision.GestureRecognizer.create_from_options(
    vision.GestureRecognizerOptions(
        base_options=python.BaseOptions(model_asset_path=GESTURE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=STATIC_CONF,
        min_hand_presence_confidence=STATIC_CONF,
    )
)

GESTURE_NAMES = {
    "Closed_Fist": "Closed fist", "Open_Palm": "Open palm", "Pointing_Up": "Pointing up",
    "Thumb_Down": "Thumb down", "Thumb_Up": "Thumb up", "Victory": "Victory (peace sign)",
    "ILoveYou": "I love you", "None": "No gesture matched",
}


class Camera:
    """Reads the webcam in a background thread and keeps only the newest frame."""

    def __init__(self, index=0):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.frame_time = 0.0                # when the newest frame was read from the camera
        self.fps = 0.0                       # how fast the camera really delivers frames
        self.running = True
        self.new_frame = threading.Event()   # set the moment a fresh frame arrives
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        n, t0 = 0, time.time()
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            self.frame_time = time.time()
            self.frame = f
            self.new_frame.set()
            n += 1
            if time.time() - t0 >= 1.0:
                self.fps = n / (time.time() - t0)
                n, t0 = 0, time.time()

    def stop(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


MOVE_POSE = (True, False, False, False)     # index up
SCROLL_POSE = (True, True, False, False)    # index + middle up
PALM_POSE = (True, True, True, True)        # open palm
KEYS = {"LEFT": "left", "RIGHT": "right", "UP": "up", "DOWN": "down"}

# ---------------- state ----------------
cur_x, cur_y = pyautogui.position()
pinching = dragging = False
pinch_start = 0.0
prev_scroll_y = None
history = deque()
last_swipe = 0.0
message, message_time = "", 0.0
enabled = True
cand_pose, cand_count, stable_pose = None, 0, None
app_mode = START_MODE if START_MODE in ("STATIC", "DYNAMIC") else "STATIC"
static_cand, static_count, static_label, static_score = None, 0, "", 0.0


def dist_px(a, b, w, h):
    return math.hypot((a.x - b.x) * w, (a.y - b.y) * h)


def finger_states(hand, w, h):
    """(index, middle, ring, pinky) -> True if extended. Works even if the hand is tilted."""
    wrist = hand[0]
    return tuple(
        dist_px(wrist, hand[tip], w, h) > dist_px(wrist, hand[pip], w, h)
        for tip, pip in zip((8, 12, 16, 20), (6, 10, 14, 18))
    )


def finger_states_3d(world):
    """(index, middle, ring, pinky) -> True if extended, from real 3D distances in metres.
    Does not depend on how the hand is rotated or tilted toward the camera."""
    def d(a, b):
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
    wrist = world[0]
    return tuple(d(wrist, world[tip]) > EXT_RATIO * d(wrist, world[pip])
                 for tip, pip in zip((8, 12, 16, 20), (6, 10, 14, 18)))


RULE_NAMES = {
    (True, True, True, True): "Open palm",
    (False, False, False, False): "Closed fist",
    (True, False, False, False): "Pointing (index finger)",
    (True, True, False, False): "Victory (two fingers)",
    (True, True, True, False): "Three fingers",
}


def rule_label(fingers):
    """Name a pose from the four finger states (thumb not included)."""
    name = RULE_NAMES.get(fingers)
    if name:
        return name
    n = sum(fingers)
    return f"{n} finger{'s' if n != 1 else ''} up"


class OneEuro:
    """Adaptive smoothing: steady when the hand is slow, almost no lag when it is fast."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:                      # first sample: no smoothing
            self.x_prev, self.dx_prev, self.t_prev = x, 0.0, t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt                  # speed in pixels per second
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)   # faster hand = less smoothing
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


smooth_level = min(max(SMOOTHING_START, 1), len(SMOOTHING_LEVELS)) - 1      # index into SMOOTHING_LEVELS
filter_x = OneEuro(*SMOOTHING_LEVELS[smooth_level])
filter_y = OneEuro(*SMOOTHING_LEVELS[smooth_level])


def set_smoothing(step):
    """Make the cursor smoother (step = -1) or faster (step = +1) while the program runs."""
    global smooth_level
    smooth_level = min(max(smooth_level + step, 0), len(SMOOTHING_LEVELS) - 1)
    min_cutoff, beta = SMOOTHING_LEVELS[smooth_level]
    for f in (filter_x, filter_y):
        f.min_cutoff, f.beta = min_cutoff, beta
    print(f"Smoothing level {smooth_level + 1}/{len(SMOOTHING_LEVELS)}")


def reset_filters():
    filter_x.reset()
    filter_y.reset()


def move_cursor(tx, ty, t):
    global cur_x, cur_y
    sx, sy = filter_x(tx, t), filter_y(ty, t)
    if math.hypot(sx - cur_x, sy - cur_y) < 1.5:     # ignore sub-pixel shake
        return
    cur_x, cur_y = sx, sy
    set_cursor(cur_x, cur_y)


def release_all():
    global pinching, dragging
    if dragging:
        pyautogui.mouseUp()
    pinching = dragging = False


def switch_mode(new_mode):
    """Switch between STATIC and DYNAMIC and clear anything left over from the old mode."""
    global app_mode, prev_scroll_y, cand_pose, cand_count, stable_pose
    global static_cand, static_count, static_label, static_score
    if new_mode == app_mode:
        return
    release_all()                                    # never leave a mouse button held down
    reset_filters()
    history.clear()
    prev_scroll_y = None
    cand_pose, cand_count, stable_pose = None, 0, None
    static_cand, static_count, static_label, static_score = None, 0, "", 0.0
    app_mode = new_mode
    print(f"Switched to {new_mode} mode")


def detect_swipe(now):
    while history and now - history[0][0] > SWIPE_WINDOW:
        history.popleft()
    if len(history) < 4:
        return None
    _, x0, y0 = history[0]
    _, x1, y1 = history[-1]
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) > SWIPE_DIST and abs(dx) > 2 * abs(dy):
        return "RIGHT" if dx > 0 else "LEFT"
    if abs(dy) > SWIPE_DIST and abs(dy) > 2 * abs(dx):
        return "DOWN" if dy > 0 else "UP"
    return None


print(f"Started in {app_mode} mode.  Keys: s = static, d = dynamic, [ ] = smoothing, p = pause, q = quit")
cam = Camera()
last_ts = 0
prev_t, fps, det_ms, sw_ms = time.time(), 0.0, 0.0, 0.0

try:
    while True:
        # wake up the instant a new frame arrives (no polling delay)
        if not cam.new_frame.wait(0.1):
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue
        cam.new_frame.clear()
        frame = cam.frame
        frame_t = cam.frame_time
        if frame is None:
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-3))
        prev_t = now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        last_ts = max(int(now * 1000), last_ts + 1)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t0 = time.perf_counter()
        gesture = None
        if app_mode == "STATIC":
            result = recognizer.recognize_for_video(mp_image, last_ts)
            if result.gestures:
                gesture = result.gestures[0][0]          # best guess: name + confidence
        else:
            result = detector.detect_for_video(mp_image, last_ts)
        det_ms = 0.9 * det_ms + 0.1 * (time.perf_counter() - t0) * 1000
        hand = result.hand_landmarks[0] if result.hand_landmarks else None
        mode = "NO HAND"

        # camera box that maps to the full screen (same shape as your screen)
        bw = BOX_W
        bh = BOX_W * (w / h) * (SCREEN_H / SCREEN_W)
        bx0, bx1 = 0.5 - bw / 2, 0.5 + bw / 2
        by0, by1 = BOX_CY - bh / 2, BOX_CY + bh / 2

        if hand:
            for lm in hand:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 0, 0), -1)

        if app_mode == "STATIC":
            # ---------- static mode: only name the pose, never touch the mouse ----------
            if hand:
                g_label = gesture.category_name if gesture else "None"
                g_score = gesture.score if gesture else 0.0
                world = result.hand_world_landmarks[0] if result.hand_world_landmarks else None
                fingers = finger_states_3d(world) if world else finger_states(hand, w, h)
                if g_label != "None" and g_score >= MODEL_MIN_SCORE:
                    shown, score = GESTURE_NAMES.get(g_label, g_label), g_score
                else:                                    # model unsure (tilted hand?): use our finger rules
                    shown, score = rule_label(fingers) + " [rules]", None
                if shown == static_cand:                 # label must hold for STABLE_FRAMES frames
                    static_count += 1
                else:
                    static_cand, static_count = shown, 1
                if static_count >= STABLE_FRAMES:
                    static_label, static_score = static_cand, score
                if static_label:
                    mode = static_label if static_score is None else f"{static_label} ({static_score:.2f})"
                else:
                    mode = "Detecting..."
                finger_text = "fingers  " + "  ".join(
                    f"{n}:{'UP' if up else 'down'}"
                    for n, up in zip(("index", "middle", "ring", "pinky"), fingers))
                cv2.putText(frame, finger_text, (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 1)
                cv2.putText(frame, f"pretrained model said: {g_label} ({g_score:.2f})", (10, 112),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            else:
                static_cand, static_count, static_label, static_score = None, 0, "", 0.0
                cv2.putText(frame, "no hand found: more light, whole hand in view, 40-70 cm away",
                            (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        elif hand and enabled:
            # pose must hold for STABLE_FRAMES frames before it counts
            raw = finger_states(hand, w, h)
            if raw == cand_pose:
                cand_count += 1
            else:
                cand_pose, cand_count = raw, 1
            if cand_count >= STABLE_FRAMES:
                stable_pose = cand_pose
            pose = stable_pose

            palm_size = max(dist_px(hand[0], hand[9], w, h), 1)
            ratio = dist_px(hand[4], hand[8], w, h) / palm_size

            tx = float(np.interp(hand[8].x, (bx0, bx1), (0, SCREEN_W - 1)))
            ty = float(np.interp(hand[8].y, (by0, by1), (0, SCREEN_H - 1)))

            if pinching or (pose == MOVE_POSE and ratio < PINCH_ON):
                mode = "PINCH"
            elif pose == MOVE_POSE:
                mode = "MOVE"
            elif pose == SCROLL_POSE:
                mode = "SCROLL"
            elif pose == PALM_POSE:
                mode = "SWIPE"
            else:
                mode = "IDLE"

            if mode == "MOVE":
                move_cursor(tx, ty, now)

            elif mode == "PINCH":
                if not pinching:                          # pinch just started
                    pinching, dragging, pinch_start = True, False, now
                elif ratio > PINCH_OFF:                   # pinch released
                    if dragging:
                        pyautogui.mouseUp()
                    else:
                        pyautogui.click()
                        message, message_time = "CLICK", now
                    pinching = dragging = False
                else:                                     # still pinching
                    if not dragging and now - pinch_start >= DRAG_HOLD:
                        pyautogui.mouseDown()
                        dragging = True
                        message, message_time = "DRAG", now
                    if dragging:
                        move_cursor(tx, ty, now)

            elif mode == "SCROLL":
                y = (hand[8].y + hand[12].y) / 2
                if prev_scroll_y is not None:
                    dy = y - prev_scroll_y
                    if abs(dy) > SCROLL_DEADZONE:
                        amount = dy * SCROLL_GAIN if SCROLL_NATURAL else -dy * SCROLL_GAIN
                        pyautogui.scroll(int(amount))
                prev_scroll_y = y

            elif mode == "SWIPE":
                cx = float(np.mean([hand[i].x for i in (0, 5, 9, 13, 17)]))
                cy = float(np.mean([hand[i].y for i in (0, 5, 9, 13, 17)]))
                history.append((now, cx, cy))
                swipe = detect_swipe(now)
                if swipe and now - last_swipe > COOLDOWN:
                    last_swipe = now
                    history.clear()
                    pyautogui.press(KEYS[swipe])
                    message, message_time = f"SWIPE {swipe}", now

            if mode != "SCROLL":
                prev_scroll_y = None
            if mode != "SWIPE":
                history.clear()
            if mode != "MOVE" and not dragging:      # start fresh when you return to pointing
                reset_filters()
        else:
            release_all()
            reset_filters()
            history.clear()
            prev_scroll_y = None
            cand_pose, cand_count, stable_pose = None, 0, None
            if hand and not enabled:
                mode = "PAUSED"

        # ---------------- preview window ----------------
        # software delay: from the moment the frame was read to the moment the action was sent
        sw_ms = 0.9 * sw_ms + 0.1 * (time.time() - frame_t) * 1000
        if app_mode == "DYNAMIC":                        # the box only matters when controlling the mouse
            cv2.rectangle(frame, (int(bx0 * w), int(by0 * h)), (int(bx1 * w), int(by1 * h)),
                          (255, 255, 0), 1)
            cv2.putText(frame, f"Smoothing {smooth_level + 1}/{len(SMOOTHING_LEVELS)}   "
                               "[ = smoother   ] = faster", (10, h - 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        else:
            cv2.putText(frame, "Static mode: mouse is NOT controlled", (10, h - 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, "s = static | d = dynamic | [ ] = smoothing | p = pause | q = quit",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"{app_mode} | {mode}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"CAM {cam.fps:.0f}fps | DETECT {det_ms:.0f}ms | SW {sw_ms:.0f}ms | LOOP {fps:.0f}fps",
                    (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if now - message_time < 1.0:
            cv2.putText(frame, message, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (0, 255, 0), 3)

        cv2.imshow("Air control (s static, d dynamic, p pause, q quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            enabled = not enabled
        elif key == ord("s"):
            switch_mode("STATIC")
        elif key == ord("d"):
            if app_mode != "DYNAMIC":
                switch_mode("DYNAMIC")
                enabled = True                           # start live, not paused
        elif key == ord("["):
            set_smoothing(-1)
        elif key == ord("]"):
            set_smoothing(+1)
finally:
    release_all()
    cam.stop()
    cv2.destroyAllWindows()