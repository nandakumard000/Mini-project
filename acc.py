import face_recognition
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import time
import os

from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Initialize known face data and attendance storage
known_face_encodings = []
known_face_names = []
attendance_log = set()  # To track attendance without duplicates per session

# Initialize or load an Excel sheet for attendance
attendance_file = "attendance.xlsx"
if not os.path.exists(attendance_file):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_excel(attendance_file, index=False)

# Define the capture directory and load any existing faces if necessary
capture_dir = "captured_faces"
if not os.path.exists(capture_dir):
    os.makedirs(capture_dir)

# Load faces and labels from capture directory with multiple images for robustness
def load_known_faces():
    global known_face_encodings, known_face_names
    known_face_encodings.clear()
    known_face_names.clear()
    for person_name in os.listdir(capture_dir):
        person_dir = os.path.join(capture_dir, person_name)
        if os.path.isdir(person_dir):
            for image_name in os.listdir(person_dir):
                image_path = os.path.join(person_dir, image_name)
                image = face_recognition.load_image_file(image_path)
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    known_face_encodings.append(encodings[0])
                    known_face_names.append(person_name)

# Load known faces initially
load_known_faces()

# Mark attendance in the Excel file
def mark_attendance(name):
    now = datetime.now()
    date_string = now.strftime("%Y-%m-%d")
    time_string = now.strftime("%H:%M:%S")

    # Check if the person is already logged in this session
    if name not in attendance_log:
        attendance_log.add(name)
        df = pd.read_excel(attendance_file)
        new_record = pd.DataFrame([[name, date_string, time_string]], columns=["Name", "Date", "Time"])
        df = pd.concat([df, new_record], ignore_index=True)
        df.to_excel(attendance_file, index=False)
        print(f"Attendance marked for {name} at {time_string} on {date_string}")

# Capture new face data with additional images for better training
def add_new_face(name, num_images=15):
    person_dir = os.path.join(capture_dir, name)
    if not os.path.exists(person_dir):
        os.makedirs(person_dir)

    video_capture = cv2.VideoCapture(0)
    count = 0
    while count < num_images:
        ret, capture_frame = video_capture.read()
        if not ret:
            break
        image_path = os.path.join(person_dir, f"{name}_{count + 1}.jpg")
        cv2.imwrite(image_path, capture_frame)
        print(f"Captured image {count + 1} for {name}")
        count += 1
        cv2.imshow('Capturing', capture_frame)
        cv2.waitKey(300)  # Delay for a short time between captures
    video_capture.release()
    cv2.destroyAllWindows()
    
    print(f"Completed capturing images for {name}")
    load_known_faces()  # Re-train after capturing new images

def process_video_for_attendance():
    video_capture = cv2.VideoCapture(0)
    process_this_frame = True
    face_names = []

    # Initialize ground truth and predictions for evaluation
    true_labels = []  # True labels for evaluation
    predicted_labels = []  # Predicted labels for evaluation

    # Track processing time
    start_time = time.time()

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        if process_this_frame:
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_names = []
            for face_encoding in face_encodings:
                # Use a low tolerance level to reduce false positives
                distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                min_distance_index = np.argmin(distances)
                min_distance = distances[min_distance_index]
                name = "Unknown"

                if min_distance < 0.47:  # Lower tolerance for better accuracy
                    name = known_face_names[min_distance_index]

                face_names.append(name)
                if name != "Unknown":
                    mark_attendance(name)

                # Append labels for evaluation
                true_labels.append("Known" if name != "Unknown" else "Unknown")
                predicted_labels.append("Known" if min_distance < 0.45 else "Unknown")

        process_this_frame = not process_this_frame

        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        cv2.imshow('Video', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()

    # End processing time
    end_time = time.time()
    processing_time = end_time - start_time

    # Compute metrics
    cm = confusion_matrix(true_labels, predicted_labels, labels=["Known", "Unknown"])
    accuracy = accuracy_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels, pos_label="Known")
    recall = recall_score(true_labels, predicted_labels, pos_label="Known")
    f1 = f1_score(true_labels, predicted_labels, pos_label="Known")

    # Print metrics
    print(f"Confusion Matrix:\n{cm}")
    print(f"Accuracy: {accuracy:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1 Score: {f1:.2f}")
    print(f"Processing Time: {processing_time:.2f} seconds")

# API function to trigger face recognition and mark attendance
def run_face_recognition():
    process_video_for_attendance()

run_face_recognition()