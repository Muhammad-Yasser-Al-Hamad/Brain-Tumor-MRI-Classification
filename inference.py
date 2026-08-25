import tensorflow as tf
import numpy as np
import sys
from tensorflow.keras.applications.efficientnet import preprocess_input

# 1. Load Pretrained Weights
model_path = "best_model.keras"
model = tf.keras.models.load_model(model_path)
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

def predict_mri(image_path):
    # Load and preprocess image
    img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    img_array = preprocess_input(img_array)

    # Prediction
    predictions = model.predict(img_array, verbose=0)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = np.max(predictions[0]) * 100

    print("=" * 45)
    print(f"Image Path : {image_path}")
    print(f"Diagnosis  : {predicted_class}")
    print(f"Confidence : {confidence:.2f}%")
    print("=" * 45)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        predict_mri(image_path)
    else:
        print("Usage: python inference.py <path_to_image>")