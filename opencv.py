import socket

SERVER_IP = "10.178.78.85"
SERVER_PORT = 5000

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((SERVER_IP, SERVER_PORT))


"""
Driver Monitoring System  –  v4
================================
Uses MediaPipe Tasks API (mediapipe >= 0.10.x, Python 3.13 compatible).
Auto-downloads the face_landmarker.task model on first run (~4 MB).

Detects:
  1. Eye open/closed via Eye Aspect Ratio (EAR) – 6 landmarks per eye
  2. Blink  (≤ BLINK_MAX_FRAMES closed) – no alert, just counted
  3. Drowsiness  (> DROWSY_FRAMES consecutive closed frames)
  4. Driver distraction via 3-D head pose yaw / pitch (solvePnP)

Run:  python opencv.py   |   ESC to quit
"""

import os
import urllib.request
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python               import vision as mp_vision
from mediapipe.tasks.python               import BaseOptions
from mediapipe.tasks.python.vision        import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# ── Model: auto-download if missing ─────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "face_landmarker/face_landmarker/float16/1/face_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("Downloading face_landmarker.task model (~4 MB) …")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete.")

# ── Build FaceLandmarker (VIDEO mode = synchronous, per-frame) ───────────────
opts = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionTaskRunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
)
detector = FaceLandmarker.create_from_options(opts)

# ── Eye landmark indices (same as Face Mesh 478-point model) ─────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# ── Head-pose reference landmarks & 3-D face model ──────────────────────────
NOSE_TIP    = 1
CHIN        = 152
L_EYE_OUT   = 263
R_EYE_OUT   = 33
L_MOUTH     = 287
R_MOUTH     = 57

FACE_3D = np.array([
    ( 0.000,  0.000,  0.000),
    ( 0.000, -0.330, -0.065),
    (-0.225,  0.170, -0.135),
    ( 0.225,  0.170, -0.135),
    (-0.150, -0.150, -0.125),
    ( 0.150, -0.150, -0.125),
], dtype=np.float64)

# ── Tunable thresholds ───────────────────────────────────────────────────────
EAR_THRESHOLD     = 0.20   # below → eye closed
BLINK_MAX_FRAMES  = 4      # ≤ this → normal blink (no alert)
DROWSY_FRAMES     = 20     # consecutive closed frames → drowsy
PERCLOS_WINDOW    = 90     # rolling window (frames) for PERCLOS
PERCLOS_THRESHOLD = 0.30   # fraction closed in window → drowsy
YAW_LIMIT         = 30     # degrees yaw  before "distracted"
PITCH_LIMIT       = 25     # degrees pitch before "distracted"
DISTRACT_FRAMES   = 40     # sustained frames past limits → alert

# ── State ────────────────────────────────────────────────────────────────────
closed_frames  = 0
distract_count = 0
blink_count    = 0
eye_was_closed = False
blink_f_start  = 0
frame_n        = 0
last_t         = time.time()
fps_hist       = deque(maxlen=20)
ear_hist       = deque(maxlen=PERCLOS_WINDOW)   # 1=closed, 0=open
last_drowsy    = 0.0
last_distracted = 0.0

# ── Helpers ──────────────────────────────────────────────────────────────────

def calc_ear(lm, indices, W, H):
    """Eye Aspect Ratio from 6 NormalizedLandmark objects."""
    p = [(lm[i].x * W, lm[i].y * H) for i in indices]
    A = np.linalg.norm(np.subtract(p[1], p[5]))
    B = np.linalg.norm(np.subtract(p[2], p[4]))
    C = np.linalg.norm(np.subtract(p[0], p[3]))
    return (A + B) / (2.0 * C + 1e-6)


def calc_head_pose(lm, W, H):
    """Return (yaw_deg, pitch_deg) via solvePnP."""
    img_pts = np.array([
        (lm[NOSE_TIP  ].x * W, lm[NOSE_TIP  ].y * H),
        (lm[CHIN      ].x * W, lm[CHIN      ].y * H),
        (lm[L_EYE_OUT ].x * W, lm[L_EYE_OUT ].y * H),
        (lm[R_EYE_OUT ].x * W, lm[R_EYE_OUT ].y * H),
        (lm[L_MOUTH   ].x * W, lm[L_MOUTH   ].y * H),
        (lm[R_MOUTH   ].x * W, lm[R_MOUTH   ].y * H),
    ], dtype=np.float64)

    cam = np.array([[W, 0, W / 2],
                    [0, W, H / 2],
                    [0, 0, 1    ]], dtype=np.float64)

    ok, rvec, _ = cv2.solvePnP(
        FACE_3D, img_pts, cam, np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0

    R, _ = cv2.Rodrigues(rvec)
    yaw   = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    pitch = np.degrees(np.arctan2(-R[2, 0],
                                   np.sqrt(R[2, 1]**2 + R[2, 2]**2)))
    return yaw, pitch


def draw_bar(frame, label, ratio, pos, bw=170, bh=12):
    x, y  = pos
    ratio = float(np.clip(ratio, 0, 1))
    g     = int(220 * (1 - ratio))
    r     = int(220 * ratio)
    color = (0, g, r) if ratio < 0.7 else (0, 20, 220)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (35, 35, 35), -1)
    cv2.rectangle(frame, (x, y), (x + int(bw * ratio), y + bh), color, -1)
    cv2.putText(frame, label, (x, y - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.37, (180, 180, 180), 1)


def draw_hud(frame, lines, x=10, y=10):
    lh = 22
    ov = frame.copy()
    cv2.rectangle(ov, (x, y), (x + 275, y + len(lines) * lh + 8), (15, 15, 15), -1)
    cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(frame, txt, (x + 6, y + 18 + i * lh),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)


def flash_banner(frame, text, y0, y1, bg, fn, rate=8):
    if (fn // rate) % 2 == 0:
        H, W = frame.shape[:2]
        cv2.rectangle(frame, (0, y0), (W, y1), bg, -1)
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0][0]
        cv2.putText(frame, text, ((W - tw) // 2, y0 + (y1 - y0) // 2 + 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


# ── Camera ───────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    raise RuntimeError("Camera not found.")

start_ms = int(time.time() * 1000)   # reference timestamp for MediaPipe VIDEO mode
print("Driver Monitoring System ready — press ESC to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_n += 1
    H, W = frame.shape[:2]

    # FPS
    now = time.time()
    fps_hist.append(1.0 / max(now - last_t, 1e-6))
    last_t = now
    fps    = float(np.mean(fps_hist))

    # ── Run face landmarker ───────────────────────────────────────────────────
    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts_ms    = int(time.time() * 1000) - start_ms
    result   = detector.detect_for_video(mp_img, ts_ms)

    face_found  = bool(result.face_landmarks)
    ear_avg     = 0.0
    yaw         = 0.0
    pitch       = 0.0
    eyes_closed = True   # assume closed when face absent

    if face_found:
        lm = result.face_landmarks[0]   # list of NormalizedLandmark

        # EAR
        ear_l   = calc_ear(lm, LEFT_EYE,  W, H)
        ear_r   = calc_ear(lm, RIGHT_EYE, W, H)
        ear_avg = (ear_l + ear_r) / 2.0
        eyes_closed = ear_avg < EAR_THRESHOLD

        # Head pose
        yaw, pitch = calc_head_pose(lm, W, H)

        # Draw eye landmark dots
        dot_col = (0, 50, 255) if eyes_closed else (0, 255, 120)
        for idx in LEFT_EYE + RIGHT_EYE:
            cv2.circle(frame,
                       (int(lm[idx].x * W), int(lm[idx].y * H)),
                       2, dot_col, -1)

        # Draw nose crosshair (changes colour when head turned)
        cx = int(lm[NOSE_TIP].x * W)
        cy = int(lm[NOSE_TIP].y * H)
        cross_col = (0, 50, 220) if (abs(yaw) > YAW_LIMIT or
                                      abs(pitch) > PITCH_LIMIT) else (0, 200, 80)
        cv2.drawMarker(frame, (cx, cy), cross_col, cv2.MARKER_CROSS, 22, 2)

    # ── Blink / drowsy logic ──────────────────────────────────────────────────
    ear_hist.append(1 if eyes_closed else 0)

    if eyes_closed:
        closed_frames += 1
        if not eye_was_closed:
            eye_was_closed = True
            blink_f_start  = frame_n
    else:
        if eye_was_closed:
            if (frame_n - blink_f_start) <= BLINK_MAX_FRAMES:
                blink_count += 1          # short → blink
        eye_was_closed = False
        closed_frames  = 0

    alert_drowsy  = closed_frames > DROWSY_FRAMES
    pclose        = sum(ear_hist) / max(len(ear_hist), 1)
    alert_perclos = pclose >= PERCLOS_THRESHOLD and len(ear_hist) == PERCLOS_WINDOW

    # ── Distraction logic ─────────────────────────────────────────────────────
    # Triggered when face absent OR head rotated past limits for sustained time.
    # 4× faster recovery than accumulation so brief hiccups don't latch.
    looking_away = (not face_found
                    or abs(yaw)   > YAW_LIMIT
                    or abs(pitch) > PITCH_LIMIT)

    distract_count = (distract_count + 1    if looking_away else
                      max(0, distract_count - 4))

    alert_distracted = distract_count > DISTRACT_FRAMES

    # ── HUD ───────────────────────────────────────────────────────────────────
    ec = (0, 50, 255) if eyes_closed else (0, 220, 100)
    dc = (0, 50, 255) if looking_away else (0, 220, 100)

    hud = [
        (f"FPS    : {fps:5.1f}",                             (170, 170, 170)),
        (f"Face   : {'Found'  if face_found else 'NOT FOUND'}",
                                                              (0, 220, 100) if face_found else (0, 50, 255)),
        (f"EAR    : {ear_avg:.3f}  (thr {EAR_THRESHOLD})",   ec),
        (f"Eyes   : {'OPEN'   if not eyes_closed else 'CLOSED'}", ec),
        (f"Blinks : {blink_count}",                          (170, 170, 170)),
        (f"Yaw    : {yaw:+.1f}°  (±{YAW_LIMIT}°)",          dc),
        (f"Pitch  : {pitch:+.1f}°  (±{PITCH_LIMIT}°)",      dc),
        (f"Distr  : {distract_count}/{DISTRACT_FRAMES}",     dc),
    ]
    draw_hud(frame, hud)

    draw_bar(frame, "Drowsy risk",
             closed_frames / DROWSY_FRAMES, (10, 210))
    draw_bar(frame, "Distraction risk",
             distract_count / DISTRACT_FRAMES, (10, 240))
    draw_bar(frame, f"PERCLOS ({PERCLOS_WINDOW}f)",
             pclose / PERCLOS_THRESHOLD, (10, 270))

    # ── Alerts ────────────────────────────────────────────────────────────────
    now = time.time()
    if alert_drowsy or alert_perclos:
        # Cooldown prevents spamming server: Only send every 3 seconds
        if (now - last_drowsy) > 3.0:
            sock.send("DROWSY\n".encode())
            last_drowsy = now

        msg = "  DROWSINESS ALERT  " if alert_drowsy else "  DROWSY (PERCLOS)  "
        flash_banner(frame, msg, H - 70, H, (0, 0, 180), frame_n)

    if alert_distracted:
        # Cooldown prevents spamming server: Only send every 3 seconds
        if (now - last_distracted) > 3.0:
            sock.send("DISTRACTED\n".encode())
            last_distracted = now

        reason = ("  DRIVER NOT FOUND  " if not face_found
                  else "  DRIVER DISTRACTED  ")
        flash_banner(frame, reason, 0, 58, (10, 100, 200), frame_n)

    # Eye-state indicator dot (top-right)
    dot = (0, 50, 255) if eyes_closed else (0, 220, 100)
    cv2.circle(frame, (W - 32, 32), 20, dot, -1)
    cv2.putText(frame, "E", (W - 41, 39),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)

    cv2.imshow("Driver Monitoring System", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
print(f"Session ended.  Blinks counted: {blink_count}")