import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# Step 1: Load and prepare dataset
def load_dataset(data_path):
    images = []
    labels = []
    
    for label in os.listdir(data_path):
        folder_path = os.path.join(data_path, label)
        if os.path.isdir(folder_path):
            for img_name in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_name)
                image = cv2.imread(img_path)
                image = cv2.resize(image, (100, 100))  # Resize to your preference
                images.append(image)
                labels.append(label)
    
    return np.array(images), np.array(labels)

data_path = 'dataset'
X, y = load_dataset(data_path)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_onehot = to_categorical(y_encoded)

# Normalize images
X = X / 255.0

# Step 2: Create CNN model
def create_model(num_classes):
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = create_model(len(le.classes_))

# Step 3: Train the model
model.fit(X, y_onehot, epochs=10, batch_size=32, validation_split=0.2)
model.save('face_recognition_model.h5')

# Step 4: Recognize faces and mark attendance
def recognize_faces(video_source=0):
    model = load_model('face_recognition_model.h5')
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    attendance = {}

    cap = cv2.VideoCapture(video_source)
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            face_img = cv2.resize(frame[y:y+h, x:x+w], (100, 100))
            face_img = face_img / 255.0
            face_img = np.expand_dims(face_img, axis=0)
            
            predictions = model.predict(face_img)
            predicted_class = np.argmax(predictions)
            confidence = np.max(predictions)
            
            if confidence < 0.5:  # Adjust threshold as necessary
                label = "Unknown"
            else:
                label = le.inverse_transform([predicted_class])[0]
            
            attendance[label] = attendance.get(label, 0) + 1
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        cv2.imshow('Face Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Attendance:", attendance)

# Call the function to start recognizing faces
if __name__ == "__main__":
    recognize_faces()
