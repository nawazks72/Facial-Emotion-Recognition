# realtime_emotion_detection.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque, Counter
import mediapipe as mp
import time

# --- Load trained model ---
model = load_model("emotion_model.h5")
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# --- Initialize Mediapipe Face Detection ---
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# --- Start webcam ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

# --- Prediction smoothing ---
smooth_window = 15
pred_buffer = deque(maxlen=smooth_window)

# --- FPS calculation ---
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    # Convert frame to RGB for Mediapipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    if results.detections:
        # Take the largest face
        ih, iw, _ = frame.shape
        detection = max(
            results.detections,
            key=lambda d: d.location_data.relative_bounding_box.width *
                          d.location_data.relative_bounding_box.height
        )

        bboxC = detection.location_data.relative_bounding_box
        x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                     int(bboxC.width * iw), int(bboxC.height * ih)
        x, y = max(0, x), max(0, y)
        w, h = min(iw - x, w), min(ih - y, h)

        # Crop and preprocess face
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_img = gray[y:y+h, x:x+w]

        if face_img.size > 0:
            face_img = cv2.resize(face_img, (48, 48))
            face_img = face_img.astype("float32") / 255.0
            face_img = np.expand_dims(face_img, axis=(0, -1))

            # Predict emotion
            try:
                prediction = model.predict(face_img, verbose=0)
                pred_buffer.append(prediction)
                # Majority voting
                pred_classes = [np.argmax(p) for p in pred_buffer]
                most_common = Counter(pred_classes).most_common(1)[0][0]
                avg_prediction = np.mean(pred_buffer, axis=0)
                confidence = np.max(avg_prediction)
                emotion_text = f"{emotions[most_common]} ({confidence:.2f})"
            except Exception as e:
                print("Prediction error:", e)
                emotion_text = "Error"

            # Draw bounding box + emotion text
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, emotion_text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # --- FPS ---
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Show frame
    cv2.imshow('Real-time Emotion Detection', frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
