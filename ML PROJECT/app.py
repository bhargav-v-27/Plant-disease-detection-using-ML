from flask import Flask, request, jsonify, render_template
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)

# Same exact 10 classes as in plant_disease.py
demo_classes = [
    'Potato___healthy', 'Potato___Early_blight', 'Potato___Late_blight',
    'Tomato___healthy', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Apple___healthy', 'Apple___Black_rot',
    'Corn_(maize)___healthy', 'Corn_(maize)___Common_rust_'
]

print("🌿 Botanica AI Startup Sequence Initialized...")
print("Loading CNN model (this might take a second)...")
MODEL_PATH = "cnn_model.keras"

if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully from", MODEL_PATH)
else:
    print("❌ Critical Error: Model file not found. Ensure cnn_model.keras is in the project directory.")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "AI Model not found on the server."}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded."}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename."}), 400

    if file:
        # Read the image directly from the uploaded stream
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"error": "Could not process the uploaded image."}), 400

        # Identical preprocessing to plant_disease.py
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_cnn = cv2.resize(img_rgb, (128, 128))
        img_cnn = preprocess_input(img_cnn.astype(np.float32))
        img_cnn = np.expand_dims(img_cnn, axis=0)

        # Predict
        pred = model.predict(img_cnn, verbose=0)
        class_idx = np.argmax(pred)
        class_name_orig = demo_classes[class_idx]
        confidence = float(pred[0][class_idx])

        # Prettify the class name (e.g., 'Potato___Early_blight' -> 'Potato - Early Blight')
        display_name = class_name_orig.replace('___', ' - ').replace('_', ' ').title()

        return jsonify({
            "class": display_name,
            "confidence": round(confidence * 100, 2),
            "original_class": class_name_orig
        })

if __name__ == '__main__':
    print("🚀 Starting Flask Server at http://127.0.0.1:5000")
    app.run(debug=True)
