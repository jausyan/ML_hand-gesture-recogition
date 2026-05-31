import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import sys

# Konfigurasi
MODEL_PATH = 'hand_model.pkl'
CLASS_NAMES = ['Batu', 'Gunting', 'Kertas']

def normalize_landmarks(landmarks):
    """Fungsi normalisasi koordinat agar sesuai dengan data training."""
    temp_landmark_list = []
    base_x, base_y = landmarks[0].x, landmarks[0].y
    
    for landmark in landmarks:
        temp_landmark_list.append(landmark.x - base_x)
        temp_landmark_list.append(landmark.y - base_y)
        
    max_value = max(list(map(abs, temp_landmark_list)))
    if max_value == 0:
        return [0.0] * 42
    
    return [n / max_value for n in temp_landmark_list]

def main():
    # 1. Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model '{MODEL_PATH}' tidak ditemukan!")
        sys.exit(1)
        
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully.")

    # 2. Inisialisasi MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    mp_draw = mp.solutions.drawing_utils

    # 3. Inisialisasi Kamera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Tidak bisa membuka webcam.")
        sys.exit(1)

    print("\n=== Hand Gesture Inference Aktif ===")
    print("Tekan 'q' di jendela gambar untuk keluar.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip dan konversi warna
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Proses MediaPipe
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Gambar Landmark
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Preprocessing
                landmarks = normalize_landmarks(hand_landmarks.landmark)
                
                # Prediksi
                prediction_prob = model.predict_proba([landmarks])[0]
                class_id = np.argmax(prediction_prob)
                confidence = prediction_prob[class_id]
                label = CLASS_NAMES[class_id]

                # Output ke Terminal
                print(f"\rDeteksi: {label: <8} | Confidence: {confidence*100:.1f}%", end="")

                # Output ke Frame
                color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255)
                cv2.putText(frame, f"{label} ({confidence*100:.1f}%)", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        cv2.imshow('Hand Gesture Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("\n\nMematikan sistem...")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
