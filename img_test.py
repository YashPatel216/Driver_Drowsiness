import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load the trained model
model = tf.keras.models.load_model("final_drowsiness_model.h5")

# Define class labels (match the training order)
class_labels = ['Drowsy', 'Non Drowsy']

# Image size (same as training)
img_size = (224, 224)

# Test images
test_images = [
    "test_images/img1.png",
    "test_images/img2.png",
    "test_images/img3.png"
]

# Prediction function
def predict_image(img_path):
    img = image.load_img(img_path, target_size=img_size)
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0]
    predicted_class = class_labels[np.argmax(prediction)]
    confidence = np.max(prediction)

    print(f"{os.path.basename(img_path)} ➜ {predicted_class} ({confidence * 100:.2f}%)")

# Run predictions
print("\n🔍 Prediction on test images:")
for img_path in test_images:
    predict_image(img_path)
