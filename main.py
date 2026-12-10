import cv2
import mediapipe as mp
import numpy as np
import joblib
import time

from pathlib import Path
from collections import deque, Counter

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from feature_extraction import (
    extract_84_features_corrected,
    compute_features
)

# ==========================================
# 1. LOAD TRAINED SVM MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

bundle = joblib.load(
    BASE_DIR / "models" / "deployment_bundle.pkl"
)

model = bundle["model"]
encoder = bundle["label_encoder"]

threshold = bundle["confidence_threshold"]

print("SVM model loaded successfully!")


# ==========================================
# 2. INITIALIZE MEDIAPIPE
# ==========================================

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(
            BASE_DIR / "models" / "hand_landmarker.task"
        )
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3
)

detector = vision.HandLandmarker.create_from_options(
    options
)


# ==========================================
# 3. HAND LANDMARK CONNECTIONS
# ==========================================

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_landmarks(frame, result):

    h, w = frame.shape[:2]

    for hand in result.hand_landmarks:

        points = [
            (int(lm.x * w), int(lm.y * h))
            for lm in hand
        ]

        for start, end in CONNECTIONS:

            cv2.line(
                frame,
                points[start],
                points[end],
                (0, 255, 0),
                2
            )

        for point in points:

            cv2.circle(
                frame,
                point,
                4,
                (0, 0, 255),
                -1
            )


# ==========================================
# 4. OPEN LAPTOP WEBCAM
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    detector.close()
    raise RuntimeError("Unable to open webcam")

print("Webcam started!")
print("Press Q to exit")

history = deque(maxlen=10)

start_time = time.monotonic()
last_timestamp = -1

previous_time = time.perf_counter()


# ==========================================
# 5. CONTINUOUS LIVE PREDICTION
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Unable to read webcam frame")
            break

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame)
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        timestamp = max(
            timestamp,
            last_timestamp + 1
        )

        last_timestamp = timestamp

        result = detector.detect_for_video(
            mp_image,
            timestamp
        )

        prediction = "No hand detected"
        raw_prediction = "-"
        margin = 0.0

        color = (0, 0, 255)

        if result.hand_landmarks:

            draw_landmarks(frame, result)

            # Extract 84 coordinates
            coords = extract_84_features_corrected(
                result
            )

            coords = coords.reshape(1, 84)

            # Generate 142 features
            features = compute_features(coords)
            indices = np.array(bundle["feature_indices"], dtype=int)
            features = features[:, indices]

            # Predict alphabet
            predicted_class = model.predict(features)

            raw_prediction = encoder.inverse_transform(
                predicted_class
            )[0]

            # Calculate SVM decision margin
            scores = np.asarray(
                model.decision_function(features)
            ).ravel()

            sorted_scores = np.sort(scores)

            margin = float(
                sorted_scores[-1] - sorted_scores[-2]
            )

            if margin >= threshold:

                history.append(raw_prediction)

                best_letter, count = Counter(history).most_common(1)[0]
                if len(history) >= 5 and count / len(history) >= 0.7:
                     prediction = best_letter
                else:
                    prediction = "Detecting..."

                color = (0, 255, 0)

            else:

                history.clear()
                prediction = "Uncertain"
                color = (0, 165, 255)

        else:

            history.clear()

        # Calculate FPS
        current_time = time.perf_counter()

        fps = 1 / max(
            current_time - previous_time,
            0.000001
        )

        previous_time = current_time

        # Display prediction panel
        cv2.rectangle(
            frame,
            (0, 0),
            (frame.shape[1], 125),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"Prediction: {prediction}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Raw prediction: {raw_prediction}",
            (15, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Hands: {len(result.hand_landmarks)}",
            (15, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Margin: {margin:.4f} | FPS: {fps:.1f}",
            (15, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Real-Time ISL Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("Webcam closed successfully")