import cv2
import numpy as np
import os
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'play_model.h5')

# ===========================================================
# Função para extrair frames de um vídeo
# ===========================================================
def extract_frames(video_path, img_size=(64, 64), max_frames=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    success, frame = cap.read()
    count = 0

    while success and count < max_frames:
        frame = cv2.resize(frame, img_size)
        frame = frame / 255.0  # normaliza
        frames.append(frame)
        success, frame = cap.read()
        count += 1

    cap.release()
    return np.array(frames)


# ===========================================================
# ETAPA 1 — TREINAR O MODELO COM VÍDEOS
# ===========================================================
def train_model(dataset_dir, epochs=10):
    classes = ['passe', 'corrida']
    X, y = [], []

    # verifica se há pelo menos 1 vídeo por classe
    for idx, cls in enumerate(classes):
        folder = os.path.join(dataset_dir, cls)
        if not os.path.exists(folder) or len(os.listdir(folder)) == 0:
            raise ValueError(f"🚨 A pasta '{cls}' está vazia ou não existe. Adicione pelo menos 1 vídeo em '{folder}'.")

        for video_file in os.listdir(folder):
            if video_file.endswith('.mp4'):
                video_path = os.path.join(folder, video_file)
                frames = extract_frames(video_path)
                if frames.shape[0] == 0:
                    continue
                X.append(np.mean(frames, axis=0))  # média dos frames
                y.append(idx)

    if len(X) == 0:
        raise ValueError("Não há frames válidos para treinar. Adicione vídeos corretos.")

    X = np.array(X)
    y = np.array(y)
    y = np.eye(len(classes))[y]  # one-hot encoding

    # criar o modelo
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(len(classes), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X, y, epochs=epochs, batch_size=1)
    model.save(MODEL_PATH)
    print(f"✅ Modelo salvo em {MODEL_PATH}")


# ===========================================================
# ETAPA 2 — FAZER PREDIÇÃO DE UM VÍDEO
# ===========================================================
def predict_play_type(video_path):
    if not os.path.exists(MODEL_PATH):
        return "Modelo não encontrado. Treine o modelo primeiro."

    model = load_model(MODEL_PATH)
    frames = extract_frames(video_path)
    if frames.shape[0] == 0:
        return "Vídeo sem frames válidos."

    avg_frame = np.mean(frames, axis=0).reshape(1, 64, 64, 3)
    prediction = model.predict(avg_frame)
    label = np.argmax(prediction)
    classes = ['corrida', 'passe']
    return classes[label]
