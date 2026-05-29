import cv2
import time
import sys
import os

# Append current directory to path to ensure local imports work smoothly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils import ProctorState, draw_cyber_text, NEON_CYAN, NEON_RED, WHITE
from face_detection import FaceDetector
from head_pose import HeadPoseEstimator
from eye_tracking import EyeTracker
from phone_detection import ThreadedYOLODetector

class FaceLandmarksWrapper:
    def __init__(self, landmark_list):
        self.landmark = landmark_list


def main():
    """
    Main entry point for 'EyeQ AI - Smart Exam Proctoring System'.
    Orchestrates the webcam capture, computer vision pipelines, scoring, and HUD overlay.
    """
    print("=================================================================")
    print("           EYEQ AI - SMART EXAM PROCTORING SYSTEM                ")
    print("=================================================================")
    print("[EyeQ AI] Starting components...")

    # 1. Initialize Proctoring Session State & Logs
    # (Will automatically create violations.txt and screenshots/ in this folder)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    proctor_state = ProctorState(workspace_path=base_dir)

    # 2. Instantiate Detection Sub-Modules
    face_detector = FaceDetector()
    head_pose_estimator = HeadPoseEstimator()
    eye_tracker = EyeTracker()
    
    # 3. Instantiate and Start Asynchronous YOLOv8 thread
    model_path = os.path.join(base_dir, "models", "yolov8n.pt")
    yolo_detector = ThreadedYOLODetector(model_name=model_path, conf_threshold=0.42)
    yolo_detector.start()

    # 4. Initialize MediaPipe Face Landmarker (Refined Landmarks / 478 landmarks are enabled by default)
    print("[EyeQ AI] Initializing MediaPipe FaceLandmarker...")
    model_path = os.path.join(base_dir, "models", "face_landmarker.task")
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=4,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE
    )
    face_mesh = vision.FaceLandmarker.create_from_options(options)

    # 5. Connect to the System Webcam
    print("[EyeQ AI] Connecting to webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[CRITICAL ERROR] Could not access webcam. Please check your connection.")
        yolo_detector.stop()
        return

    # Attempt to request High-Definition 720p (falls back gracefully if unsupported)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Read dimensions to position UI elements dynamically
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[EyeQ AI] Camera resolution initialized at: {actual_w}x{actual_h}")

    # FPS Calculation Variables
    prev_frame_time = time.time()
    fps = 0.0

    print("[EyeQ AI] Boot complete. Press 'q' in the camera window to safely exit.")
    print("=================================================================")

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("[EyeQ AI Alert] Dropped frame or webcam disconnected.")
                time.sleep(0.03)
                continue

            # Mirror the frame for a more natural look
            frame = cv2.flip(frame, 1)

            # --- A. Asynchronous YOLOv8 Processing ---
            # Feed current frame buffer to the background thread
            yolo_detector.update_frame(frame)

            # --- B. Single-Pass MediaPipe Face Landmarker Run ---
            # MediaPipe expects RGB; OpenCV is BGR
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            mesh_results = face_mesh.detect(mp_image)

            # Extract face meshes and wrap them to maintain legacy solutions compatibility
            multi_face_landmarks = [
                FaceLandmarksWrapper(face) for face in mesh_results.face_landmarks
            ] if mesh_results.face_landmarks else []

            # --- C. Run Proctoring Analysis Sub-Pipelines ---
            
            # 1. Face Count and Presence Check (triggers Missing Face / Multiple Persons)
            face_violation = face_detector.process(frame, multi_face_landmarks, proctor_state)
            
            pose_violation = False
            eye_violation = False
            
            # If at least one face is successfully tracked, analyze gaze and orientation
            if multi_face_landmarks and len(multi_face_landmarks) > 0:
                primary_face = multi_face_landmarks[0]
                
                # 2. 3D Head Pose Estimation (triggers Looking Away)
                pose_violation = head_pose_estimator.process(frame, primary_face, proctor_state)
                
                # 3. Eye Gaze Tracking and Drowsiness EAR checking (triggers Eyes Off-Screen)
                eye_violation = eye_tracker.process(frame, primary_face, proctor_state)

                # Check calibration transition
                if not proctor_state.is_calibrated:
                    proctor_state.calibration_frames += 1
                    if proctor_state.calibration_frames >= proctor_state.calibration_limit:
                        # Compute baselines
                        if proctor_state.yaw_history:
                            proctor_state.baseline_yaw = sum(proctor_state.yaw_history) / len(proctor_state.yaw_history)
                        if proctor_state.pitch_history:
                            proctor_state.baseline_pitch = sum(proctor_state.pitch_history) / len(proctor_state.pitch_history)
                        if proctor_state.roll_history:
                            proctor_state.baseline_roll = sum(proctor_state.roll_history) / len(proctor_state.roll_history)
                        if proctor_state.gaze_history:
                            proctor_state.baseline_gaze_ratio = sum(proctor_state.gaze_history) / len(proctor_state.gaze_history)
                        
                        proctor_state.is_calibrated = True
                        print(f"[EyeQ AI] Calibration Complete! Baselines - Yaw: {proctor_state.baseline_yaw:.2f}, Pitch: {proctor_state.baseline_pitch:.2f}, Gaze Ratio: {proctor_state.baseline_gaze_ratio:.3f}")

            # 4. Asynchronous YOLOv8 Object Draw (triggers Cell Phone / Suspicious Object)
            phone_violation = yolo_detector.process_and_draw(frame, proctor_state)

            # --- D. Aggregated Core Assessment ---
            is_any_active_violation = face_violation or pose_violation or eye_violation or phone_violation
            proctor_state.update_scores_smoothly(is_any_active_violation)

            # --- E. Draw Cyber HUD and Displays ---
            # Compute real-time pipeline frame rate
            current_time = time.time()
            fps = 1.0 / (current_time - prev_frame_time + 1e-6)
            prev_frame_time = current_time

            # Generate advanced glowing HUD widgets and overlays
            proctor_state.draw_hud(frame, fps)

            # Display the result inside the high-tech OpenCV GUI
            cv2.imshow("EyeQ AI - Smart Exam Proctoring System", frame)

            # Keyboard Shortcuts Router
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[EyeQ AI] Terminating proctor session by user request...")
                break
            elif key == ord('r'):
                # Reset metrics and clear warnings
                print("[EyeQ AI] Resetting active proctoring counts, scores, and baseline calibration...")
                proctor_state.cheat_score = 0.0
                proctor_state.attention_score = 100.0
                for v_name in proctor_state.violation_counts:
                    proctor_state.violation_counts[v_name] = 0
                proctor_state.active_alerts.clear()
                proctor_state.recent_logs = []
                
                # Reset calibration
                proctor_state.is_calibrated = False
                proctor_state.calibration_frames = 0
                proctor_state.yaw_history.clear()
                proctor_state.pitch_history.clear()
                proctor_state.roll_history.clear()
                proctor_state.gaze_history.clear()

    except Exception as e:
        print(f"[CRITICAL APPLICATION EXCEPTION] {e}")
        import traceback
        traceback.print_exc()

    finally:
        # --- F. Safe Telemetry shutdown & Resource Release ---
        print("[EyeQ AI] Shutting down background tasks...")
        yolo_detector.stop()
        cap.release()
        cv2.destroyAllWindows()
        if 'face_mesh' in locals() or 'face_mesh' in globals():
            try:
                face_mesh.close()
            except Exception:
                pass
        print("[EyeQ AI] Proctoring session closed. All log outputs saved to violations.txt.")
        print("=================================================================")

if __name__ == "__main__":
    main()
