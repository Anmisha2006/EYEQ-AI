import sys
import os

print("--- Checking Dependency Imports for EyeQ AI ---")
try:
    import cv2
    print(f"[OK] OpenCV is successfully loaded: Version {cv2.__version__}")
except Exception as e:
    print(f"[ERROR] Failed to load OpenCV: {e}")

try:
    import mediapipe as mp
    print("[OK] MediaPipe is successfully loaded")
except Exception as e:
    print(f"[ERROR] Failed to load MediaPipe: {e}")

try:
    import ultralytics
    from ultralytics import YOLO
    print(f"[OK] Ultralytics (YOLOv8) is successfully loaded: Version {ultralytics.__version__}")
except Exception as e:
    print(f"[ERROR] Failed to load Ultralytics: {e}")

try:
    import cvzone
    print("[OK] cvzone is successfully loaded")
except Exception as e:
    print(f"[ERROR] Failed to load cvzone: {e}")

try:
    import numpy as np
    print(f"[OK] NumPy is successfully loaded: Version {np.__version__}")
except Exception as e:
    print(f"[ERROR] Failed to load NumPy: {e}")

print("-----------------------------------------------")
