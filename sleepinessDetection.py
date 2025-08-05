import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from playsound import playsound
import threading
import mediapipe as mp

# Load the trained model
model = tf.keras.models.load_model("final_drowsiness_model.h5")

# Class labels (should match training order)
class_labels = ['Drowsy', 'Non Drowsy']

# Constants
IMAGE_SIZE = (224, 224)
ALARM_PATH = "alarm.wav"

# For consecutive drowsy frames
drowsy_frame_count = 0
drowsy_threshold = 15  # Alarm after 15 consecutive drowsy frames

# MediaPipe Face Mesh setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                  refine_landmarks=True, min_detection_confidence=0.5)

# Indices for left and right eyes landmarks in MediaPipe Face Mesh
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

def calculate_eye_aspect_ratio(landmarks, eye_indices, image_width, image_height):
    # Extract the eye landmarks
    eye = []
    for idx in eye_indices:
        lm = landmarks[idx]
        x, y = int(lm.x * image_width), int(lm.y * image_height)
        eye.append((x, y))
    eye = np.array(eye)

    # Calculate EAR
    top = np.linalg.norm(eye[1] - eye[5])
    bottom = np.linalg.norm(eye[2] - eye[4])
    ear = (top + bottom) / (2.0 * np.linalg.norm(eye[0] - eye[3]))
    return ear

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image_height, image_width = frame.shape[:2]

    # MediaPipe processing
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    ear = None
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        left_ear = calculate_eye_aspect_ratio(landmarks, LEFT_EYE_IDX, image_width, image_height)
        right_ear = calculate_eye_aspect_ratio(landmarks, RIGHT_EYE_IDX, image_width, image_height)
        ear = (left_ear + right_ear) / 2.0

    # Preprocess frame for model
    img = cv2.resize(frame, IMAGE_SIZE)
    img_array = img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    closed_eye_threshold = 0.22  # EAR threshold for closed eyes

    # Predict
    prediction = model.predict(img_array)[0]  # [Drowsy, Non Drowsy]
    predicted_index = np.argmax(prediction)
    predicted_label = class_labels[predicted_index]
    confidence = prediction[predicted_index]

    # Debug prints
    print(f"EAR: {ear}, Prediction: {prediction}, Predicted label: {predicted_label}, Confidence: {confidence}")

    # Override prediction if EAR below threshold
    if ear is not None and ear < closed_eye_threshold:
        print("Closed eye detected, overriding prediction to Drowsy")
        predicted_label = 'Drowsy'
        confidence = 1.0

    is_drowsy = (predicted_label == "Drowsy")

    label_text = f"{predicted_label} ({confidence * 100:.1f}%)"
    color = (0, 0, 255) if is_drowsy else (0, 255, 0)

    # Display label
    cv2.putText(frame, f"Status: {label_text}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("Driver Drowsiness Detection", frame)

    # Alarm logic
    if is_drowsy:
        drowsy_frame_count += 1
        if drowsy_frame_count >= drowsy_threshold:
            # threading.Thread(target=play_alarm, daemon=True).start()
            drowsy_frame_count = 0  # Reset to prevent alarm spam
    else:
        drowsy_frame_count = 0

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
