import cv2
import mediapipe as mp
import numpy as np
import os
import urllib.request
import time

# -----------------------------
# MediaPipe setup
# -----------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "hand_landmarker.task"
)

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# Alphabet Recognition Model Setup (All 26 Letters A-Z)
# -----------------------------

ONNX_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "alphabet_model.onnx"
)
MODEL_DOWNLOAD_URL = (
    "https://huggingface.co/hermitkk/alphabet-classifier/resolve/main/outputs/exports/alphabet_model.onnx"
)

# Automatically download the pre-trained 26-letter model if not already present
if not os.path.exists(ONNX_MODEL_PATH):
    print("Downloading 26-letter alphabet recognition model (alphabet_model.onnx)...")
    try:
        urllib.request.urlretrieve(MODEL_DOWNLOAD_URL, ONNX_MODEL_PATH)
        print("Model downloaded successfully!")
    except Exception as e:
        print(f"Error downloading model: {e}")

# Load the neural network using OpenCV's built-in DNN engine
alphabet_net = cv2.dnn.readNetFromONNX(ONNX_MODEL_PATH)
ALPHABET_CLASSES = [chr(ord("A") + i) for i in range(26)] + ["blank"]

# -----------------------------
# Camera
# -----------------------------

cap = None
for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
    for index in range(3):
        temp = cv2.VideoCapture(index, backend)
        if temp.isOpened():
            ret, _ = temp.read()
            if ret:
                cap = temp
                print(f"Camera opened: index={index}, backend={backend}")
                break
        temp.release()
    if cap is not None:
        break

if cap is None:
    print("Camera is not opening! Index is not working.")
    cap.set(cv2.CAP_PROP_FPS, 30)
    exit()

# -----------------------------
# Variables
# -----------------------------

canvas = np.zeros((480, 640, 3), dtype=np.uint8)

prev_x = None
prev_y = None

smooth_x = None
smooth_y = None

recognized_text = "Draw here"
recognized_conf = 0.0
top_candidates = []
preview_crop = None

index_frames = 0
timestamp = 0
is_drawing = False

draw_hold = 0
lost_frames = 0
DRAW_ON_FRAMES = 2
DRAW_OFF_FRAMES = 6
LOST_TOLERANCE = 5
start_time = time.time()

# ---------------------------------------------
# Character recognition (All 26 Alphabets A-Z)
# ---------------------------------------------

def recognize_character(canvas):
    """
    Recognizes all 26 uppercase English alphabets (A-Z) from the air-writing canvas.
    Returns: (predicted_character, confidence, top3_candidates, preview_crop)
    """
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    coords = cv2.findNonZero(gray)

    if coords is None or len(coords) < 15:
        return "Nothing", 0.0, [], None

    x, y, w, h = cv2.boundingRect(coords)
    if w < 8 or h < 8:
        return "Too small", 0.0, [], None

    cropped = gray[y : y + h, x : x + w]

    # Square canvas with proportional margin around character (20% + 12px)
    max_dim = max(w, h)
    margin = int(max_dim * 0.20) + 12
    size = max_dim + 2 * margin
    square = np.zeros((size, size), dtype=np.uint8)
    ox = (size - w) // 2
    oy = (size - h) // 2
    square[oy : oy + h, ox : ox + w] = cropped

    # Morphological closing & dilation to connect finger-drawn stroke segments

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    square = cv2.morphologyEx(square, cv2.MORPH_CLOSE, kernel)
    square = cv2.dilate(square, kernel, iterations=1)

    # Resize to 96x96 matching MobileNetV2 input dimensions

    resized = cv2.resize(square, (96, 96), interpolation=cv2.INTER_AREA)

    # Normalized float tensor [-1.0, 1.0] (mean=0.5, std=0.5)

    normalized = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    blob = np.expand_dims(np.expand_dims(normalized, axis=0), axis=0)

    alphabet_net.setInput(blob)
    logits = alphabet_net.forward()[0]

    # Numerically stable softmax

    logits_stable = logits - np.max(logits)
    exp_logits = np.exp(logits_stable)
    probs = exp_logits / np.sum(exp_logits)

    # Rank all 26 alphabet classes

    candidates = [(ALPHABET_CLASSES[i], float(probs[i])) for i in range(26)]
    candidates.sort(key=lambda item: item[1], reverse=True)

    top_char, top_conf = candidates[0]
    blank_conf = float(probs[26]) if len(probs) > 26 else 0.0

    
    if blank_conf > 0.85 and top_conf < 0.15:
        return "Unclear", top_conf, candidates[:3], resized

    return top_char, top_conf, candidates[:3], resized


# -----------------------------
# Start detector
# -----------------------------

with HandLandmarker.create_from_options(options) as detector:

    while True:

        success, frame = cap.read()

        if not success:
            print("Frame read nahi ho raha!")
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 480))

        # OpenCV BGR -> RGB

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.time() - start_time) * 1000)

        result = detector.detect_for_video(mp_image, timestamp)

        # -----------------------------
        # Hand detected
        # -----------------------------

        is_drawing = False

        if result.hand_landmarks:
            lost_frames = 0
            hand = result.hand_landmarks[0]
            index_tip = hand[8]

            # Margin

            m = 0.02
            index_up   = hand[8].y  < hand[6].y - m
            middle_down = hand[12].y > hand[10].y - m
            ring_down   = hand[16].y > hand[14].y - m
            pinky_down  = hand[20].y > hand[18].y - m

            pose_ok = index_up and middle_down and ring_down and pinky_down

            # Stablitiy 

            if pose_ok:
                draw_hold = min(draw_hold + 1, DRAW_OFF_FRAMES)
            else:
                draw_hold = max(draw_hold - 1, 0)

            only_index_up = draw_hold >= DRAW_ON_FRAMES

            raw_x = int(index_tip.x * 640)
            raw_y = int(index_tip.y * 480)

            if smooth_x is None:
                smooth_x, smooth_y = raw_x, raw_y
            else:
                
                dist = np.hypot(raw_x - smooth_x, raw_y - smooth_y)
                alpha = 0.25 if dist < 15 else 0.6
                smooth_x = int((1 - alpha) * smooth_x + alpha * raw_x)
                smooth_y = int((1 - alpha) * smooth_y + alpha * raw_y)

            x, y = smooth_x, smooth_y

            tip_color = (0, 255, 0) if only_index_up else (0, 165, 255)
            cv2.circle(frame, (x, y), 10, tip_color, -1)

            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16),
                (0, 17), (17, 18), (18, 19), (19, 20),
                (5, 9), (9, 13), (13, 17)
            ]
            for landmark in hand:
                cv2.circle(frame, (int(landmark.x * 640), int(landmark.y * 480)), 4, (0, 255, 0), -1)
            for s, e in connections:
                cv2.line(frame,
                         (int(hand[s].x * 640), int(hand[s].y * 480)),
                         (int(hand[e].x * 640), int(hand[e].y * 480)),
                         (255, 0, 0), 2)

            # -------- Draw --------

            if only_index_up:
                is_drawing = True
                if prev_x is not None and prev_y is not None:
                    
                    cv2.line(canvas, (prev_x, prev_y), (x, y),
                             (255, 255, 255), 7, cv2.LINE_AA)
                prev_x, prev_y = x, y
            else:
                prev_x, prev_y = None, None

        else:
            
            lost_frames += 1
            if lost_frames > LOST_TOLERANCE:
                prev_x, prev_y = None, None
                smooth_x, smooth_y = None, None
                draw_hold = 0

        # -----------------------------
        # Combine camera + drawing
        # -----------------------------

        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        camera_part = cv2.bitwise_and(frame, frame, mask=mask_inv)
        drawing_part = cv2.bitwise_and(canvas, canvas, mask=mask)

        output = cv2.add(camera_part, drawing_part)

        # -----------------------------
        # Instructions & Status Header
        # -----------------------------

        cv2.putText(output, "AIR WRITING - 26 ALPHABETS (A-Z)", (20, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

        # Status badge
        if is_drawing:
            cv2.putText(output, "[STATUS: DRAWING]", (450, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(output, "[STATUS: READY]", (460, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        cv2.putText(output, "Point ONLY index finger to write", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        cv2.putText(output, "C = Clear  |  R = Recognize  |  Q = Quit", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # -----------------------------
        # Result Panel (Bottom)
        # -----------------------------

        panel = np.zeros((100, 640, 3), dtype=np.uint8)

        # Output label
        cv2.putText(panel, "Output:", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        if recognized_text not in ["Not recognized", "Draw here", "Nothing", "Too small", "Unclear"]:
            # Display big letter + confidence
            cv2.putText(panel, recognized_text, (135, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)

            conf_str = f"({recognized_conf * 100:.1f}%)"
            cv2.putText(panel, conf_str, (195, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 128), 2)

            # Top alternatives
            if top_candidates:
                alt_text = "Top: " + ", ".join([f"{c}: {p*100:.0f}%" for c, p in top_candidates])
                cv2.putText(panel, alt_text, (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 1)
        else:
            cv2.putText(panel, recognized_text, (135, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 200, 255), 2)
            cv2.putText(panel, "Draw with index finger, then press 'R' to recognize A-Z", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

        # Show thumbnail of preprocessed character
        if preview_crop is not None:
            preview_bgr = cv2.cvtColor(preview_crop, cv2.COLOR_GRAY2BGR)
            preview_thumb = cv2.resize(preview_bgr, (78, 78))
            cv2.rectangle(preview_thumb, (0, 0), (77, 77), (0, 255, 255), 1)
            panel[11:89, 542:620] = preview_thumb
            cv2.putText(panel, "Input", (562, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

        output = np.vstack([output, panel])

        cv2.imshow("Air Writing Recognition", output)

        # -----------------------------
        # Keyboard
        # -----------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("c") or key == ord("C"):
            draw_hold = 0
            lost_frames = 0
            canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            prev_x = None
            prev_y = None
            smooth_x = None
            smooth_y = None
            index_frames = 0
            recognized_text = "Draw here"
            recognized_conf = 0.0
            top_candidates = []
            preview_crop = None
            print("Canvas cleared")

        elif key == ord("r") or key == ord("R"):
            recognized_text, recognized_conf, top_candidates, preview_crop = recognize_character(canvas)
            print(f"Recognized: {recognized_text} ({recognized_conf * 100:.1f}%)")

        elif key == ord("q") or key == ord("Q"):
            break

# -----------------------------
# Close
# -----------------------------

cap.release()
cv2.destroyAllWindows()
