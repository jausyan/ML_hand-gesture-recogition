import cv2
import mediapipe as mp
import csv
import os
import numpy as np

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Nama file dataset
DATASET_FILE = 'dataset.csv'

def normalize_landmarks(landmarks):
    """
    Normalisasi koordinat agar relatif terhadap titik pergelangan tangan (wrist)
    dan diskalakan agar konsisten.
    """
    temp_landmark_list = []
    base_x, base_y = landmarks[0].x, landmarks[0].y
    
    for landmark in landmarks:
        temp_landmark_list.append(landmark.x - base_x)
        temp_landmark_list.append(landmark.y - base_y)
        
    # Normalisasi skala (opsional tapi disarankan)
    max_value = max(list(map(abs, temp_landmark_list)))
    def normalize_(n):
        return n / max_value
    
    temp_landmark_list = list(map(normalize_, temp_landmark_list))
    return temp_landmark_list

def collect_data(label, samples_count=200):
    cap = cv2.VideoCapture(0)
    count = 0
    print(f"Mengumpulkan data untuk Label: {label}. Tekan 's' untuk mulai merekam.")
    
    recording = False
    
    while count < samples_count:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame secara horizontal untuk mirror effect
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        status_text = f"Status: {'RECORDING' if recording else 'READY'}"
        cv2.putText(frame, f"Label: {label} | Count: {count}/{samples_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, "Tekan 's' untuk START, 'q' untuk QUIT", (10, 450), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                if recording:
                    # Ambil landmark dan normalisasi
                    landmarks = normalize_landmarks(hand_landmarks.landmark)
                    
                    # Simpan ke CSV
                    with open(DATASET_FILE, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([label] + landmarks)
                    
                    count += 1
        
        cv2.imshow("Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            recording = True
        elif key == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print(f"Selesai! {count} data untuk label {label} telah disimpan.")

if __name__ == "__main__":
    print("=== Kolektor Data Handpose ===")
    print("0: Batu (Rock)")
    print("1: Gunting (Scissors)")
    print("2: Kertas (Paper)")
    
    target_label = input("Masukkan Label yang ingin direkam (0/1/2): ")
    if target_label in ['0', '1', '2']:
        collect_data(int(target_label))
    else:
        print("Label tidak valid!")
