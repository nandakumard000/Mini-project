import face_recognition
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os

# Initialize known face data and attendance storage
known_face_encodings = []
known_face_names = []
attendance_log = set()  # To track attendance without duplicates per session

# Initialize a new Excel sheet or load an existing one
attendance_file = "attendance.xlsx"
if not os.path.exists(attendance_file):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_excel(attendance_file, index=False)

# Define the capture directory and load any existing faces if necessary
capture_dir = "captured_faces"
if not os.path.exists(capture_dir):
    os.makedirs(capture_dir)

# Initialize the webcam
video_capture = cv2.VideoCapture(0)

# Load faces and labels from capture directory
def load_known_faces():
    global known_face_encodings, known_face_names
    for person_name in os.listdir(capture_dir):
        person_dir = os.path.join(capture_dir, person_name)
        if os.path.isdir(person_dir):
            for image_name in os.listdir(person_dir):
                image_path = os.path.join(person_dir, image_name)
                image = face_recognition.load_image_file(image_path)
                encoding = face_recognition.face_encodings(image)
                if encoding:
                    known_face_encodings.append(encoding[0])
                    known_face_names.append(person_name)

load_known_faces()

# Mark attendance in the Excel file
def mark_attendance(name):
    now = datetime.now()
    date_string = now.strftime("%Y-%m-%d")
    time_string = now.strftime("%H:%M:%S")

    # Check if the person is already logged in this session
    if name not in attendance_log:
        attendance_log.add(name)

        # Load the existing Excel sheet
        df = pd.read_excel(attendance_file)

        # Append the new record
        new_record = pd.DataFrame([[name, date_string, time_string]], columns=["Name", "Date", "Time"])
        df = pd.concat([df, new_record], ignore_index=True)

        # Save the updated Excel sheet
        df.to_excel(attendance_file, index=False)
        print(f"Attendance marked for {name} at {time_string} on {date_string}")

# Face detection and attendance marking loop
process_this_frame = True
while True:
    # Capture a frame of video
    ret, frame = video_capture.read()
    if not ret:
        break

    # Only process every other frame for efficiency
    if process_this_frame:
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces and compute encodings
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        
        face_names = []
        for face_encoding in face_encodings:
            # Compare to known faces
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            if True in matches:
                best_match_index = np.argmin(face_recognition.face_distance(known_face_encodings, face_encoding))
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            face_names.append(name)
            if name != "Unknown":
                mark_attendance(name)  # Log attendance for recognized person

    process_this_frame = not process_this_frame

    # Display the results
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

        # Draw a label with the name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

    # Display the video feed
    cv2.imshow('Video', frame)

    # Press 'q' to quit the program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the window
video_capture.release()
cv2.destroyAllWindows()
