import cv2
import numpy as np
import os
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense
import tensorflow as tf

MODEL_PATH = 'plays/play_model.h5'

# 1️⃣ Função para extrair frames do vídeo
def extract_frames(video_path, size=(64, 64), max_frames=20):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0
    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, size)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame / 255.0)
        count += 1
    cap.release()
    return np.array(frames)

# 2️⃣ Função para criar o modelo
def build_model():
    model = Sequential([
        TimeDistributed(Conv2D(16, (3,3), activation='relu'), input_shape=(None, 64, 64, 3)),
        TimeDistributed(MaxPooling2D((2,2))),
        TimeDistributed(Flatten()),
        LSTM(32),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# 3️⃣ Treinar modelo (apenas quando tiver dataset)
def train_model(dataset_dir='dataset', epochs=10):
    X, y = [], []

    for label, cls in enumerate(['passe', 'corrida']):
        path = os.path.join(dataset_dir, cls)
        for file in os.listdir(path):
            if file.endswith('.mp4'):
                video_path = os.path.join(path, file)
                frames = extract_frames(video_path)
                if len(frames) == 0:
                    continue
                X.append(frames)
                y.append(label)

    X = np.array(X)
    y = np.array(y)

    model = build_model()
    model.fit(X, y, epochs=epochs, batch_size=2, validation_split=0.2)
    model.save(MODEL_PATH)
    return model

# 4️⃣ Função para carregar ou criar modelo
def get_model():
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    else:
        return build_model()

# 5️⃣ Função de predição para usar no Django
def predict_play_type(video_path):
    model = get_model()
    frames = extract_frames(video_path)
    if len(frames) == 0:
        return 'indefinido'
    frames = np.expand_dims(frames, axis=0)
    pred = model.predict(frames)
    label = np.argmax(pred)
    return 'passe' if label == 0 else 'corrida'
