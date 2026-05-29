# EyeQ AI - Smart Exam Proctoring System

EyeQ AI is a state-of-the-art, real-time AI-powered exam proctoring system. It combines multi-threaded computer vision pipelines, 3D head pose estimation, precise iris gaze tracking, and asynchronous object detection (YOLOv8) inside a premium, interactive cyber-HUD dashboard. 

Natively migrated to the modern **MediaPipe Tasks API**, EyeQ AI is fully optimized for modern Python environments (including Python 3.13) on Windows, macOS, and Linux.

---

## 🌟 Key Features

*   **⚡ Multi-Threaded YOLOv8 Engine**: Runs object detection (YOLOv8 Nano) asynchronously in a background thread to maintain fluid **30+ FPS** camera acquisition and UI updates without CPU bottlenecking.
*   **🎯 Dynamic Baseline Calibration**: Instantly calibrates baseline metrics in the first 1.5 seconds of tracking. All head pose angles and gaze ratios are shifted relative to your natural posture, eliminating drift and false positives. Press `r` to recalibrate instantly!
*   **📱 Robust Cell Phone Tracking**: Uses a highly sensitive base detection threshold (`0.25`) with a 6-frame debounce tracker to aggressively flag mobile phones anywhere in the frame (center or corners) without transient false alarms.
*   **💻 Position Bezel Filtering**: Intelligently ignores laptop bounding boxes located at the bottom of the viewport to prevent the student's primary exam device from triggering false positives.
*   **👁️ precise Gaze & Eye Aperture Tracking**: Tracks precise iris positions, gaze directions (Left, Right, Center), eye aspect ratios (EAR), and monitors for drowsiness or off-screen cheating.
*   **🤖 Futuristic Cyber-HUD Dashboard**: Renders dynamic telemetry sidebar indicators (Yaw, Pitch, Roll angles, EAR), dynamic attention scores, real-time suspicion levels, event counters, and a scrolling live-terminal log panel.

---

## 🛠️ Installation & Setup

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/Anmisha2006/EYEQ-AI.git
    cd EYEQ-AI
    ```

2.  **Create and Activate a Virtual Environment**:
    ```powershell
    # On Windows (PowerShell)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    
    # On Windows (Command Prompt)
    .venv\Scripts\activate.bat
    
    # On macOS / Linux
    source .venv/bin/activate
    ```

3.  **Install Required Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Automatic Resource Pre-fetching**:
    The system will automatically download `face_landmarker.task` and `yolov8n.pt` to the `models/` directory on its first launch—no manual downloads required!

---

## 🚀 Running the System

To start the proctoring surveillance session, simply run:

```bash
python main.py
```

---

## 🎮 Interactive Session Controls

Focus the camera viewport window to use these live shortcut keys:

*   **`r`** : **Reset & Recalibrate**: Instantly resets the attention level (100%), cheat suspicion (0%), violation counters, and starts a fresh 1.5-second baseline posture calibration.
*   **`q`** : **Safe Quit**: Safely releases background threads, shuts down the camera, and saves the session logs to `violations.txt`.

---

## 📁 Project Directory Map

```text
├── models/                  # Stored AI weights (YOLOv8 model, FaceLandmarker task)
├── screenshots/             # Captured automated JPEG evidence of violations
├── main.py                  # Orchestrator & OpenCV main loop runner
├── utils.py                 # Cyber-HUD UI renderer, ProctorState scoring, loggers
├── face_detection.py        # Face presence tracking & crowd counters
├── head_pose.py             # 3D Yaw/Pitch/Roll vector projection mathematics
├── eye_tracking.py          # Eyelid EAR ratios, iris crosshairs, gaze directions
├── phone_detection.py       # Asynchronous YOLOv8 threaded phone tracker
├── violations.txt           # Session log report (Timestamped event listings)
└── .gitignore               # Standard exclusions (excludes virtualenv, models, logs)
```

---

## 📜 Surveillance Telemetry Logging

All active events are recorded inside `violations.txt` with microsecond precision:
```text
--- EyeQ AI Proctoring Session Started ---
[15:44:12] SYSTEM SURVEILLANCE ACTIVE
[15:44:28] Mobile Phone Detected
[15:44:33] Looking Away
[15:44:48] Eyes Off-Screen
```
