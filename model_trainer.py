import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Dataset directory
data_dir = 'archive 2/Driver Drowsiness Dataset (DDD)'  # Corrected path with forward slashes for compatibility

# Image parameters
img_size = (224, 224)
batch_size = 32
epochs = 10

# Load Haar cascades for eye detection
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

def calculate_eye_aspect_ratio(eye):
    # Calculate vertical distances
    top = np.linalg.norm(eye[1] - eye[5])
    bottom = np.linalg.norm(eye[2] - eye[4])
    ear = (top + bottom) / (2.0 * np.linalg.norm(eye[0] - eye[3]))
    return ear

def detect_eyes_and_calculate_ear(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(eyes) == 0:
        return None
    # For simplicity, take the first detected eye region
    (ex, ey, ew, eh) = eyes[0]
    eye_region = gray[ey:ey+eh, ex:ex+ew]
    # Approximate eye landmarks as corners of the eye region rectangle
    eye_points = np.array([
        [ex, ey],
        [ex + ew//2, ey],
        [ex + ew, ey],
        [ex + ew, ey + eh//2],
        [ex + ew, ey + eh],
        [ex + ew//2, ey + eh]
    ])
    ear = calculate_eye_aspect_ratio(eye_points)
    return ear

def filter_images_by_ear(data_dir, threshold=0.25, closed_eye_threshold=0.18):
    filtered_image_paths = []
    labels = []
    ear_values = {'Drowzy': [], 'Non Drowzy': []}
    for label in ['Drowzy', 'Non Drowzy']:
        folder_path = os.path.join(data_dir, label)
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(folder_path, filename)
                ear = detect_eyes_and_calculate_ear(image_path)
                if ear is None:
                    print(f"Warning: No eyes detected in {image_path}, including image.")
                    filtered_image_paths.append(image_path)
                    labels.append(label)
                    continue
                ear_values[label].append(ear)
                # If closed eye detected (EAR below closed_eye_threshold), label as Drowzy
                if ear < closed_eye_threshold:
                    filtered_image_paths.append(image_path)
                    labels.append('Drowzy')
                # Otherwise, cross-check ear with folder label
                elif label == 'Drowzy' and ear < threshold:
                    filtered_image_paths.append(image_path)
                    labels.append(label)
                elif label == 'Non Drowzy' and ear >= threshold:
                    filtered_image_paths.append(image_path)
                    labels.append(label)
                else:
                    print(f"Image {image_path} filtered out due to EAR mismatch.")
    # Log EAR values for analysis
    for label in ear_values:
        if ear_values[label]:
            avg_ear = sum(ear_values[label]) / len(ear_values[label])
            print(f"Average EAR for {label}: {avg_ear:.3f}")
    return filtered_image_paths, labels

# Custom data generator to yield images and labels from filtered paths
class CustomDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, image_paths, labels, batch_size, img_size, shuffle=True):
        self.image_paths = image_paths
        self.labels = labels
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index):
        batch_paths = self.image_paths[index*self.batch_size:(index+1)*self.batch_size]
        batch_labels = self.labels[index*self.batch_size:(index+1)*self.batch_size]
        images = []
        for path in batch_paths:
            img = cv2.imread(path)
            img = cv2.resize(img, self.img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = preprocess_input(img)
            images.append(img)
        images = np.array(images)
        labels_encoded = [0 if label == 'Drowzy' else 1 for label in batch_labels]
        labels_categorical = tf.keras.utils.to_categorical(labels_encoded, num_classes=2)
        return images, labels_categorical

    def on_epoch_end(self):
        if self.shuffle:
            temp = list(zip(self.image_paths, self.labels))
            np.random.shuffle(temp)
            self.image_paths, self.labels = zip(*temp)

# Filter images based on EAR
filtered_image_paths, filtered_labels = filter_images_by_ear(data_dir)

# Split into training and validation sets
split_index = int(len(filtered_image_paths) * 0.8)
train_paths = filtered_image_paths[:split_index]
train_labels = filtered_labels[:split_index]
val_paths = filtered_image_paths[split_index:]
val_labels = filtered_labels[split_index:]

# Create data generators
train_generator = CustomDataGenerator(train_paths, train_labels, batch_size, img_size)
val_generator = CustomDataGenerator(val_paths, val_labels, batch_size, img_size)

# Load MobileNetV2 base model
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False  # Freeze the base model

# Build the model
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(2, activation='softmax')  # 2 classes
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Model summary
model.summary()

# Optional: Save best model checkpoint
checkpoint = ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True, mode='max')

# Train the model
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    callbacks=[checkpoint]
)

# Save the final model
model.save("final_drowsiness_model.h5")
print("✅ Model training complete and saved as final_drowsiness_model.h5")
