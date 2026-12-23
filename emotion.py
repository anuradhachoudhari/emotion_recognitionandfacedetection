import os
import cv2
from deepface import DeepFace
import pandas as pd
from datetime import datetime

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Initialize webcam
cap = cv2.VideoCapture(0)

# Prepare CSV file
csv_file = "customer_feedback.csv"
try:
    df = pd.read_csv(csv_file)
except FileNotFoundError:
    df = pd.DataFrame(columns=["In-Time", "Out-Time", "Emotion"])
    df.to_csv(csv_file, index=False)

face_present = False
session_emotions = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame for faster processing
    frame_small = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)

    try:
        # Detect emotions
        result = DeepFace.analyze(frame_small, actions=['emotion'], enforce_detection=False, detector_backend='opencv')
        emotion = result['dominant_emotion']

        if not face_present:
            in_time = datetime.now()
            session_emotions = []
            face_present = True

        session_emotions.append(emotion)

        # Display on screen
        cv2.putText(frame, f"Emotion: {emotion}", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    except:
        # Face disappeared → end session
        if face_present:
            out_time = datetime.now()
            dominant_emotion = max(set(session_emotions), key=session_emotions.count)
            df = df.append({"In-Time": in_time, "Out-Time": out_time, "Emotion": dominant_emotion}, ignore_index=True)
            df.to_csv(csv_file, index=False)
            print(f"Session saved: {in_time} → {out_time}, Emotion: {dominant_emotion}")
            face_present = False
            session_emotions = []

    cv2.imshow("Customer Feedback Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        # Save ongoing session if face still detected
        if face_present:
            out_time = datetime.now()
            dominant_emotion = max(set(session_emotions), key=session_emotions.count)
            df = df.append({"In-Time": in_time, "Out-Time": out_time, "Emotion": dominant_emotion}, ignore_index=True)
            df.to_csv(csv_file, index=False)
            print(f"Session saved: {in_time} → {out_time}, Emotion: {dominant_emotion}")
        break

cap.release()
cv2.destroyAllWindows()
print("All sessions saved to customer_feedback.csv")
