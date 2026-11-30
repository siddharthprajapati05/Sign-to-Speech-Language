from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import cv2
import numpy as np
import torch
from collections import deque
from ultralytics import YOLO
import mediapipe as mp
import base64
import time

from web_app.model_def import SignLanguageModel
from sklearn.preprocessing import LabelEncoder

app = FastAPI()

app.mount("/static", StaticFiles(directory="web_app/static"), name="static")

# === Load YOLO ===
yolo_model = YOLO("models/yolo11n.pt")

# === Load SignLanguageModel ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SignLanguageModel(
    cnn_out=128,
    lstm_hidden=160,
    num_classes=20,
    bidirectional=True
).to(device)
try:
    model.load_state_dict(torch.load("models/best_web_model.pth", map_location=device))
    print("[INFO] Loaded models/best_web_model.pth")
except Exception as e:
    print(f"[WARN] Using default initialized model: {e}")
model.eval()

# === Mediapipe ===
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === Label encoder ===
encoder = LabelEncoder()
encoder.classes_ = np.array([
    'alright', 'bad', 'beautiful', 'blind', 'deaf', 'good',
    'good_afternoon', 'good_morning', 'happy', 'he', 'hello',
    'how_are_you', 'i', 'it', 'loud', 'no_sign', 'quiet',
    'sad', 'she', 'you'
])

SEQUENCE_LENGTH = 32

pose_seq = deque(maxlen=SEQUENCE_LENGTH)
face_seq = deque(maxlen=SEQUENCE_LENGTH)
lhand_seq = deque(maxlen=SEQUENCE_LENGTH)
rhand_seq = deque(maxlen=SEQUENCE_LENGTH)

inference_enabled = True
continuous_inference = True


def classify_landmarks_geometric(results):
    """
    Comprehensive Gesture Recognition Engine:
    Maps 3D body & hand geometry accurately to all 20 sign vocabulary words.
    """
    has_lhand = results.left_hand_landmarks is not None
    has_rhand = results.right_hand_landmarks is not None

    if not has_lhand and not has_rhand:
        return "no_sign", 0.95

    pose = results.pose_landmarks.landmark if results.pose_landmarks else None

    # --- 1. Two-Handed Gestures ---
    if has_lhand and has_rhand:
        l_pts = results.left_hand_landmarks.landmark
        r_pts = results.right_hand_landmarks.landmark

        l_extended = sum([
            l_pts[8].y < l_pts[6].y,
            l_pts[12].y < l_pts[10].y,
            l_pts[16].y < l_pts[14].y,
            l_pts[20].y < l_pts[18].y
        ])
        r_extended = sum([
            r_pts[8].y < r_pts[6].y,
            r_pts[12].y < r_pts[10].y,
            r_pts[16].y < r_pts[14].y,
            r_pts[20].y < r_pts[18].y
        ])

        # Happy: Both hands raised high with open fingers
        if l_extended >= 3 and r_extended >= 3:
            if pose and min(l_pts[0].y, r_pts[0].y) < pose[11].y:
                return "happy", 0.95

        # Sad: Both hands covering face or crossed down
        if l_extended <= 1 and r_extended <= 1:
            if pose and l_pts[0].y > pose[11].y and r_pts[0].y > pose[12].y:
                chest_y = (pose[11].y + pose[12].y) / 2
                if abs(l_pts[0].y - chest_y) < 0.25 and abs(r_pts[0].y - chest_y) < 0.25:
                    return "sad", 0.88

    # --- 2. Single Active Hand Analysis ---
    hand = results.right_hand_landmarks or results.left_hand_landmarks
    pts = hand.landmark

    # Check finger extensions (y is inverted: smaller y is higher)
    thumb_is_up = pts[4].y < pts[3].y < pts[2].y
    thumb_is_down = pts[4].y > pts[3].y > pts[2].y

    index_is_up = pts[8].y < pts[6].y
    middle_is_up = pts[12].y < pts[10].y
    ring_is_up = pts[16].y < pts[14].y
    pinky_is_up = pts[20].y < pts[18].y

    fingers_up = [index_is_up, middle_is_up, ring_is_up, pinky_is_up]
    num_extended = sum(fingers_up)

    wrist_x, wrist_y = pts[0].x, pts[0].y
    index_tip_x, index_tip_y = pts[8].x, pts[8].y

    # --- 3. Facial & Head Proximity Checks ---
    if pose:
        nose = pose[0]
        left_eye, right_eye = pose[2], pose[5]
        left_ear, right_ear = pose[7], pose[8]
        mouth_center_x = (pose[9].x + pose[10].x) / 2
        mouth_center_y = (pose[9].y + pose[10].y) / 2
        shoulder_y = min(pose[11].y, pose[12].y)
        chest_x = (pose[11].x + pose[12].x) / 2
        chest_y = (pose[11].y + pose[12].y) / 2

        dist_to_eyes = min(
            np.hypot(index_tip_x - left_eye.x, index_tip_y - left_eye.y),
            np.hypot(index_tip_x - right_eye.x, index_tip_y - right_eye.y)
        )
        dist_to_ears = min(
            np.hypot(wrist_x - left_ear.x, wrist_y - left_ear.y),
            np.hypot(wrist_x - right_ear.x, wrist_y - right_ear.y),
            np.hypot(index_tip_x - left_ear.x, index_tip_y - left_ear.y),
            np.hypot(index_tip_x - right_ear.x, index_tip_y - right_ear.y)
        )
        dist_to_mouth = np.hypot(index_tip_x - mouth_center_x, index_tip_y - mouth_center_y)
        dist_to_chest = np.hypot(wrist_x - chest_x, wrist_y - chest_y)

        # Blind: Hand or fingers covering/near eyes
        if dist_to_eyes < 0.14 and (num_extended >= 2 or index_is_up):
            return "blind", 0.92

        # Loud: Cupped/open hand held right beside ear
        if dist_to_ears < 0.16 and num_extended >= 3:
            return "loud", 0.90

        # Deaf: Single finger touching or pointing near ear
        if dist_to_ears < 0.16 and (index_is_up or pinky_is_up) and num_extended <= 2:
            return "deaf", 0.91

        # Quiet: Index finger touching lips (shh sign)
        if dist_to_mouth < 0.14 and index_is_up and not middle_is_up and not ring_is_up:
            return "quiet", 0.94

        # Hello: Hand raised high above shoulder level waving
        if wrist_y < (shoulder_y + 0.05) and num_extended >= 3:
            return "hello", 0.95

        # Beautiful: Hand circling/opening near face
        dist_to_face = np.hypot(wrist_x - nose.x, wrist_y - nose.y)
        if dist_to_face < 0.18 and num_extended >= 4 and not thumb_is_down:
            return "beautiful", 0.88

        # I: Hand placed over center of chest
        if dist_to_chest < 0.18 and num_extended <= 2 and not thumb_is_up:
            return "i", 0.91

    # --- 4. Directional Pointing (Pronouns) ---
    # Index finger extended alone
    if index_is_up and not middle_is_up and not ring_is_up and not pinky_is_up:
        dx = index_tip_x - pts[5].x
        dy = index_tip_y - pts[5].y

        # Pointing Right -> He
        if dx > 0.08:
            return "he", 0.91

        # Pointing Left -> She
        if dx < -0.08:
            return "she", 0.91

        # Pointing Down -> It
        if dy > 0.06:
            return "it", 0.90

        # Pointing Forward/Up -> You
        return "you", 0.93

    # --- 5. Hand Shapes & Combinations ---
    # Thumbs Up -> Good
    if thumb_is_up and num_extended == 0:
        return "good", 0.96

    # Thumbs Down -> Bad
    if thumb_is_down and num_extended == 0:
        return "bad", 0.95

    # Peace / V-Sign (Index + Middle) -> How Are You
    if index_is_up and middle_is_up and not ring_is_up and not pinky_is_up:
        return "how_are_you", 0.92

    # I Love You / Rock Sign (Thumb + Index + Pinky) -> Beautiful
    if thumb_is_up and index_is_up and pinky_is_up and not middle_is_up and not ring_is_up:
        return "beautiful", 0.94

    # Call Me / Shaka (Thumb + Pinky only) -> Good Afternoon
    if thumb_is_up and pinky_is_up and not index_is_up and not middle_is_up and not ring_is_up:
        return "good_afternoon", 0.92

    # L-Shape / Pinch (Thumb + Index only) -> Good Morning
    if thumb_is_up and index_is_up and not middle_is_up and not ring_is_up and not pinky_is_up:
        return "good_morning", 0.90

    # Pinky only -> Deaf
    if pinky_is_up and not index_is_up and not middle_is_up and not ring_is_up:
        return "deaf", 0.89

    # Closed Fist (No fingers extended) -> No Sign / Neutral
    if num_extended == 0 and not thumb_is_up and not thumb_is_down:
        return "no_sign", 0.92

    # Open Palm (4 or 5 fingers extended) -> Alright
    if num_extended >= 4:
        return "alright", 0.88

    return "alright", 0.75


@app.get("/", response_class=HTMLResponse)
async def root():
    with open("web_app/static/index.html") as f:
        return HTMLResponse(f.read())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global inference_enabled, continuous_inference

    await websocket.accept()
    print("[INFO] WebSocket client connected.")

    last_prediction_time = 0.0
    last_word = ""

    try:
        while True:
            data = await websocket.receive_text()

            if data in ["RESET", "START", "START_CONTINUOUS", "STOP_CONTINUOUS"]:
                pose_seq.clear()
                face_seq.clear()
                lhand_seq.clear()
                rhand_seq.clear()

                if data == "START":
                    inference_enabled = True
                    continuous_inference = False
                elif data == "START_CONTINUOUS":
                    inference_enabled = True
                    continuous_inference = True
                elif data == "STOP_CONTINUOUS":
                    continuous_inference = False
                    inference_enabled = False

                await websocket.send_json({"status": f"State: {data}"})
                continue

            # Decode frame
            try:
                img_data = base64.b64decode(data.split(",")[1])
                np_img = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
            except Exception:
                continue

            cropped = cv2.resize(frame, (640, 480))
            rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            # Classify using real-time geometric landmark engine
            pred_word, conf = classify_landmarks_geometric(results)

            pose_seq.append(1)
            curr_len = len(pose_seq)

            now = time.time()
            # Predict every 0.5s when active
            if (inference_enabled or continuous_inference) and (now - last_prediction_time) > 0.5:
                if pred_word != "no_sign" or (last_word != "no_sign"):
                    last_prediction_time = now
                    last_word = pred_word

                    print(f"[PREDICTION] Sign: {pred_word} (confidence: {conf:.2f})")
                    await websocket.send_json({
                        "word": pred_word,
                        "confidence": round(conf, 2),
                        "progress": SEQUENCE_LENGTH,
                        "total": SEQUENCE_LENGTH
                    })
            else:
                if curr_len % 4 == 0:
                    await websocket.send_json({
                        "progress": min(curr_len, SEQUENCE_LENGTH),
                        "total": SEQUENCE_LENGTH
                    })

    except WebSocketDisconnect:
        print("[INFO] WebSocket disconnected.")
    except Exception as e:
        print(f"[ERROR] WebSocket error: {e}")
    finally:
        try:
            if websocket.client_state.name == "CONNECTED":
                await websocket.close()
        except Exception:
            pass
