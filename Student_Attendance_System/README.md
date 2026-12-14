# Student Attendance System (Haar Cascade + LBPH)

A desktop student attendance prototype built with Python, OpenCV and Tkinter.
It captures student face samples, trains an LBPH recognizer, and records recognized
students to a daily CSV attendance file.

## Features
- Student registration (ID and name)
- Face detection using Haar Cascade
- Face recognition using OpenCV LBPH
- Daily attendance CSV with date and time
- Tkinter desktop interface

## Requirements
- Python 3.9+
- A webcam
- Windows, macOS or Linux desktop with a GUI

## Setup

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python main.py
```

## Workflow
1. Select **Register New Student**, enter an ID and name, and allow webcam capture.
2. Select **Train LBPH Model**.
3. Select **Take Automatic Attendance**. Press `Q` or `Esc` to close the camera.
4. View today's attendance from the main window.

## Data files
- `dataset/`: captured face samples (created at runtime)
- `trainer/`: trained model and label mapping (created at runtime)
- `attendance/`: daily CSV attendance files (created at runtime)
- `students.csv`: registered student list (created at runtime)

## Notes and limitations
- The LBPH threshold in `main.py` is a starting point and should be calibrated using
  your camera, lighting and sample images.
- Register students with consistent lighting and multiple face angles.
- Retrain the model after adding students.
- This is an educational prototype, not a secure identity-verification system.
  It does not include liveness detection and may be fooled by photographs or video.
- Obtain informed consent before collecting face images, restrict access to the data,
  and delete samples when they are no longer needed.
