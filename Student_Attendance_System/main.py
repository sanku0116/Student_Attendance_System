import cv2
import csv
import json
import re
import tkinter as tk
from pathlib import Path
from datetime import datetime
from tkinter import messagebox, simpledialog
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "dataset"
TRAINER = BASE_DIR / "trainer"
ATTENDANCE = BASE_DIR / "attendance"
STUDENTS_FILE = BASE_DIR / "students.csv"
MODEL_FILE = TRAINER / "trainer.yml"
LABELS_FILE = TRAINER / "labels.json"

for folder in (DATASET, TRAINER, ATTENDANCE):
    folder.mkdir(parents=True, exist_ok=True)

CASCADE_FILE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(CASCADE_FILE)
if face_detector.empty():
    raise RuntimeError("Could not load Haar Cascade classifier.")

def get_students():
    students = {}
    if STUDENTS_FILE.exists():
        with STUDENTS_FILE.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                students[row["student_id"]] = row["name"]
    return students

def save_student(student_id, name):
    students = get_students()
    students[student_id] = name
    with STUDENTS_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["student_id", "name"])
        for sid, student_name in students.items():
            writer.writerow([sid, student_name])

def attendance_file():
    return ATTENDANCE / f"attendance_{datetime.now():%Y-%m-%d}.csv"

def mark_attendance(student_id, name):
    path = attendance_file()
    marked_ids = set()
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as f:
            marked_ids = {row["student_id"] for row in csv.DictReader(f)}
    if student_id in marked_ids:
        return False
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["student_id", "name", "date", "time"])
        now = datetime.now()
        writer.writerow([student_id, name, now.strftime("%Y-%m-%d"),
                         now.strftime("%H:%M:%S")])
    return True

def register_student():
    student_id = simpledialog.askstring("Registration", "Enter student ID:")
    if not student_id:
        return
    student_id = student_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", student_id):
        messagebox.showerror("Invalid ID", "Use letters, numbers, _ or - only.")
        return
    name = simpledialog.askstring("Registration", "Enter student name:")
    if not name or not name.strip():
        return
    name = name.strip()

    folder = DATASET / student_id
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Camera Error", "Could not open webcam.")
        return

    count = 0
    try:
        while count < 30:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )
            for (x, y, w, h) in faces:
                face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                count += 1
                cv2.imwrite(str(folder / f"{count}.jpg"), face)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"Images: {count}/30", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if count >= 30:
                    break
            cv2.imshow("Face Registration - press Q to stop", frame)
            if cv2.waitKey(100) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if count:
        save_student(student_id, name)
        messagebox.showinfo("Registration", f"Saved {count} face images for {name}.\nTrain the model next.")
    else:
        messagebox.showwarning("Registration", "No face images captured.")

def train_model():
    if not hasattr(cv2, "face"):
        messagebox.showerror("OpenCV Error", "Install opencv-contrib-python.")
        return
    students = get_students()
    faces, labels, mapping = [], [], {}
    for label, student_id in enumerate(sorted(students)):
        folder = DATASET / student_id
        if not folder.exists():
            continue
        valid_count = 0
        for image_path in folder.glob("*"):
            if image_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            faces.append(cv2.resize(image, (200, 200)))
            labels.append(label)
            valid_count += 1
        if valid_count:
            mapping[str(label)] = student_id

    if not faces:
        messagebox.showwarning("Training", "Register students and capture face images first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.asarray(labels, dtype=np.int32))
    recognizer.save(str(MODEL_FILE))
    LABELS_FILE.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    messagebox.showinfo("Training", f"Model trained with {len(faces)} images.")

def take_attendance():
    if not MODEL_FILE.exists() or not LABELS_FILE.exists():
        messagebox.showerror("Model Missing", "Register students and train the model first.")
        return
    if not hasattr(cv2, "face"):
        messagebox.showerror("OpenCV Error", "Install opencv-contrib-python.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_FILE))
    mapping = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    students = get_students()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Camera Error", "Could not open webcam.")
        return

    threshold = 65.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )
            for (x, y, w, h) in faces:
                face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                label, confidence = recognizer.predict(face)
                student_id = mapping.get(str(label))
                if student_id in students and confidence <= threshold:
                    name = students[student_id]
                    status = "Marked" if mark_attendance(student_id, name) else "Already marked"
                    color = (0, 200, 0)
                    text = f"{name}: {status}"
                else:
                    color, text = (0, 0, 255), "Unknown face"
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, text, (x, max(25, y-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("Attendance - press Q to quit", frame)
            if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

def show_text_window(title, content):
    window = tk.Toplevel(root)
    window.title(title)
    window.geometry("650x400")
    box = tk.Text(window, bg="#0f172a", fg="white", font=("Consolas", 11))
    box.pack(fill="both", expand=True, padx=12, pady=12)
    box.insert("end", content)
    box.config(state="disabled")

def view_attendance():
    path = attendance_file()
    content = path.read_text(encoding="utf-8") if path.exists() else "No attendance recorded today."
    show_text_window("Today's Attendance", content)

def view_students():
    students = get_students()
    content = "\n".join(f"ID: {sid} | Name: {name}" for sid, name in students.items())
    show_text_window("Registered Students", content or "No students registered.")

root = tk.Tk()
root.title("Student Attendance Management System")
root.geometry("760x620")
root.configure(bg="#0f172a")
root.resizable(False, False)

tk.Label(root, text="STUDENT ATTENDANCE SYSTEM",
         font=("Arial", 23, "bold"), bg="#0f172a", fg="#38bdf8").pack(pady=(35, 8))
tk.Label(root, text="Haar Cascade + LBPH Face Recognition",
         font=("Arial", 13), bg="#0f172a", fg="white").pack(pady=(0, 22))

def add_button(label, command, color):
    tk.Button(root, text=label, command=command, font=("Arial", 12, "bold"),
              bg=color, fg="white", activebackground="#334155",
              activeforeground="white", width=32, height=2,
              relief="flat", cursor="hand2").pack(pady=7)

add_button("1. Register New Student", register_student, "#2563eb")
add_button("2. Train LBPH Model", train_model, "#7c3aed")
add_button("3. Take Automatic Attendance", take_attendance, "#059669")
add_button("4. View Today's Attendance", view_attendance, "#d97706")
add_button("5. View Registered Students", view_students, "#0891b2")
add_button("Exit Application", root.destroy, "#dc2626")

tk.Label(root, text="Python | OpenCV | Tkinter",
         font=("Arial", 10), bg="#0f172a", fg="#94a3b8").pack(side="bottom", pady=14)

root.mainloop()
