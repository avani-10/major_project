import os
import time
import platform
import csv
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from sklearn.metrics.pairwise import cosine_similarity


TRAIN_DIR = "train_images"
CSV_FILE = "Attendance.csv"


# ------------------ CSV FUNCTIONS ------------------

def ensure_csv():
    """Create CSV with header if it doesn't exist."""
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "event", "time"])
        print("[INFO] Created new Attendance.csv")


def write_csv_row(name, event):
    """Append safely to CSV using csv.writer."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([name, event, now])
        print(f"[LOG] {name} -> {event} at {now}")
    except Exception as e:
        print("[ERROR] Could not write CSV row:", e)


def view_attendance():
    """Show last 50 attendance entries."""
    if not os.path.exists(CSV_FILE):
        print("[INFO] No attendance file found.")
        return
    print("\n----- Last 50 Entries -----")
    with open(CSV_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()[-50:]
        for line in lines:
            print(line.strip())
    print("---------------------------\n")


def export_to_xlsx():
    """Convert CSV → XLSX safely."""
    try:
        df = pd.read_csv(CSV_FILE, engine="python", encoding="utf-8")
        df.to_excel("Attendance.xlsx", index=False)
        print("[OK] Exported to Attendance.xlsx")
    except Exception as e:
        print("[ERROR] Cannot export to XLSX:", e)


# ------------------ MEDIAPIPE & FACE RECOGNITION SETUP ------------------

mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

def extract_face_embedding(face_img):
    """Extract simple feature vector from face using color histogram and HOG-like features"""
    if face_img.size == 0:
        return None
    
    # Resize to standard size
    face_resized = cv2.resize(face_img, (128, 128))
    
    # Convert to multiple color spaces for robust features
    gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(face_resized, cv2.COLOR_BGR2HSV)
    
    # Color histogram features
    hist_gray = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
    hist_h = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
    
    # Normalize histograms
    hist_gray = hist_gray / (hist_gray.sum() + 1e-7)
    hist_h = hist_h / (hist_h.sum() + 1e-7)
    hist_s = hist_s / (hist_s.sum() + 1e-7)
    
    # Simple gradient features (HOG-like)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    mag_hist = cv2.calcHist([magnitude.astype(np.uint8)], [0], None, [32], [0, 256]).flatten()
    mag_hist = mag_hist / (mag_hist.sum() + 1e-7)
    
    # Combine all features
    embedding = np.concatenate([hist_gray, hist_h, hist_s, mag_hist])
    return embedding


# ------------------ IMAGE LOADING ------------------

def load_images(directory):
    images = []
    names = []
    if not os.path.isdir(directory):
        print("[WARN] train_images folder missing.")
        return images, names

    for file in os.listdir(directory):
        path = os.path.join(directory, file)
        img = cv2.imread(path)
        if img is None:
            continue
        images.append(img)
        names.append(os.path.splitext(file)[0])
    print("[INFO] Loaded:", names)
    return images, names


def find_encodings(images):
    """Extract face embeddings from training images using MediaPipe"""
    encode_list = []
    
    with mp_face_detection.FaceDetection(min_detection_confidence=0.5) as face_detection:
        for img in images:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = face_detection.process(rgb)
            
            if results.detections:
                # Get the first detected face
                detection = results.detections[0]
                bboxC = detection.location_data.relative_bounding_box
                h, w, _ = img.shape
                
                # Convert to absolute coordinates
                x = int(bboxC.xmin * w)
                y = int(bboxC.ymin * h)
                width = int(bboxC.width * w)
                height = int(bboxC.height * h)
                
                # Ensure coordinates are within image bounds
                x = max(0, x)
                y = max(0, y)
                x2 = min(w, x + width)
                y2 = min(h, y + height)
                
                # Extract face region
                face_img = img[y:y2, x:x2]
                
                if face_img.size > 0:
                    embedding = extract_face_embedding(face_img)
                    if embedding is not None:
                        encode_list.append(embedding)
                    else:
                        print(f"[WARN] Could not extract embedding from image")
                else:
                    print(f"[WARN] Empty face region")
            else:
                print(f"[WARN] No face detected in training image")
    
    return encode_list


# ------------------ CAMERA HANDLING ------------------

def try_open_camera():
    """Try Raspberry Pi cam, USB cam, fallback attempts."""
    attempts = []

    system = platform.system().lower()
    if system == "windows":
        attempts.append(lambda: cv2.VideoCapture(0, cv2.CAP_DSHOW))
        attempts.append(lambda: cv2.VideoCapture(1, cv2.CAP_DSHOW))
    else:
        attempts.append(lambda: cv2.VideoCapture(0))
        attempts.append(lambda: cv2.VideoCapture("/dev/video0"))
        try:
            attempts.append(lambda: cv2.VideoCapture(0, cv2.CAP_V4L2))
        except:
            pass

    for attempt in attempts:
        cap = attempt()
        if cap is None:
            continue
        ok, _ = cap.read()
        if ok:
            print("[OK] Camera opened successfully.")
            return cap
        cap.release()

    print("[ERROR] No camera found.")
    return None


# ------------------ ATTENDANCE LOOP ------------------

def attendance_loop(encodings, names):
    cap = try_open_camera()
    if cap is None:
        return

    if len(encodings) == 0:
        print("[ERROR] No face encodings available")
        return

    state = {}  # name → {status, t0, cooldown_until}

    print("[INFO] Press 'q' to stop.\n")

    with mp_face_detection.FaceDetection(min_detection_confidence=0.5) as face_detection:
        while True:
            ret, img = cap.read()
            if not ret:
                print("[WARN] Camera read failed.")
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = face_detection.process(rgb)
            now = time.time()

            if results.detections:
                for detection in results.detections:
                    bboxC = detection.location_data.relative_bounding_box
                    h, w, _ = img.shape
                    
                    # Convert to absolute coordinates
                    x = int(bboxC.xmin * w)
                    y = int(bboxC.ymin * h)
                    width = int(bboxC.width * w)
                    height = int(bboxC.height * h)
                    
                    # Ensure coordinates are within bounds
                    x = max(0, x)
                    y = max(0, y)
                    x2 = min(w, x + width)
                    y2 = min(h, y + height)
                    
                    # Extract and encode face
                    face_img = img[y:y2, x:x2]
                    
                    if face_img.size > 0:
                        face_embedding = extract_face_embedding(face_img)
                        
                        if face_embedding is not None:
                            # Compare with known faces using cosine similarity
                            similarities = []
                            for enc in encodings:
                                sim = cosine_similarity([face_embedding], [enc])[0][0]
                                similarities.append(sim)
                            
                            # Find best match
                            max_similarity = max(similarities)
                            threshold = 0.6  # Adjust this threshold as needed
                            
                            if max_similarity > threshold:
                                idx = similarities.index(max_similarity)
                                name = names[idx].upper()
                                confidence = int(max_similarity * 100)
                                
                                # Draw bounding box
                                cv2.rectangle(img, (x, y), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(img, f"{name} ({confidence}%)", (x, y - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                            (0, 255, 0), 2)

                                # Auto login/logout logic
                                st = state.get(name, {"status": "out", "t0": 0, "cooldown": 0})

                                if st["status"] == "in":
                                    if now - st["t0"] >= 60:
                                        write_csv_row(name, "LOGOUT")
                                        st["status"] = "out"
                                        st["t0"] = now
                                        st["cooldown"] = now + 60
                                        state[name] = st
                                else:
                                    if now >= st["cooldown"]:
                                        write_csv_row(name, "LOGIN")
                                        st["status"] = "in"
                                        st["t0"] = now
                                        st["cooldown"] = 0
                                        state[name] = st
                            else:
                                # Unknown face
                                cv2.rectangle(img, (x, y), (x2, y2), (0, 0, 255), 2)
                                cv2.putText(img, "Unknown", (x, y - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                            (0, 0, 255), 2)

            cv2.imshow("Attendance Camera", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


# ------------------ MAIN MENU ------------------

def main_menu():
    ensure_csv()

    images, names = load_images(TRAIN_DIR)
    encodings = find_encodings(images)
    print(f"[INFO] Encoded {len(encodings)} faces.")

    while True:
        print("\n---- Attendance System ----")
        print("1) Mark Attendance")
        print("2) Export to XLSX")
        print("3) View Attendance")
        print("4) Exit")

        choice = input("Choose [1-4]: ").strip()

        if choice == "1":
            if len(encodings) == 0:
                print("[ERROR] No encodings found. Add images.")
                continue
            attendance_loop(encodings, names)

        elif choice == "2":
            export_to_xlsx()

        elif choice == "3":
            view_attendance()

        elif choice == "4":
            print("Goodbye!")
            break

        else:
            print("Invalid option.")


# ------------------ ENTRY POINT ------------------

if __name__ == "__main__":
    main_menu()
