from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

app = Flask(__name__)

# Load model and setup
model = load_model("gait_analysis_model.h5")


gyroscope_columns = [
    'gyroscope_right_foot_x', 'gyroscope_right_foot_y', 'gyroscope_right_foot_z',
    'gyroscope_right_shin_x', 'gyroscope_right_shin_y', 'gyroscope_right_shin_z',
    'gyroscope_right_thigh_x', 'gyroscope_right_thigh_y', 'gyroscope_right_thigh_z',
    'gyroscope_left_foot_x', 'gyroscope_left_foot_y', 'gyroscope_left_foot_z',
    'gyroscope_left_shin_x', 'gyroscope_left_shin_y', 'gyroscope_left_shin_z',
    'gyroscope_left_thigh_x', 'gyroscope_left_thigh_y', 'gyroscope_left_thigh_z'
]
segment_size = 100


scaler = StandardScaler()
label_encoder = LabelEncoder()


dummy_labels = ['stairs_down', 'stairs_up', 'sit', 'stand', 'walk', 'walk_fast', 'run', 'lie_down']
label_encoder.fit(dummy_labels)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    if not file:
        return "No file uploaded", 400

    df = pd.read_csv(file)
    df.dropna(inplace=True)

    if not set(gyroscope_columns).issubset(df.columns):
        return "Invalid file format. Required gyroscope columns missing.", 400

    # Scale and preprocess
    scaler.fit(df[gyroscope_columns])  # You should load a saved scaler in real deployment
    gyro_data = scaler.transform(df[gyroscope_columns])
    segments = []
    for start in range(0, len(df) - segment_size + 1, segment_size):
        end = start + segment_size
        segment = gyro_data[start:end]
        if segment.shape[0] == segment_size:
            segments.append(segment)

    if not segments:
        return "Not enough data for prediction.", 400

    X_input = np.array(segments)
    predictions = model.predict(X_input)
    predicted_classes = np.argmax(predictions, axis=1)
    class_names = label_encoder.inverse_transform(predicted_classes)

    # Majority vote
    final_prediction = max(set(class_names), key=list(class_names).count)

    return render_template('result.html', prediction=final_prediction)

if __name__ == '__main__':
    app.run(debug=True)
