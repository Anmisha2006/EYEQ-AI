import cv2
import numpy as np
import time
from utils import draw_cyber_text, NEON_RED, NEON_CYAN, NEON_YELLOW, WHITE

class HeadPoseEstimator:
    """
    Computes real-time 3D head orientation using MediaPipe FaceMesh landmarks,
    estimates yaw, pitch, and roll, and renders 3D projection axes on screen.
    """
    def __init__(self, yaw_threshold=18.0, pitch_threshold=15.0, consecutive_frame_alert=15):
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self.consecutive_frame_alert = consecutive_frame_alert
        
        # Debounce/Violation tracking
        self.violation_frame_counter = 0
        self.is_looking_away = False
        
        # Pre-defined 3D Standard Face Model coordinates (world space)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye outer corner
            (225.0, 170.0, -135.0),      # Right eye outer corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ], dtype=np.float32)

    def process(self, frame, face_landmarks, proctor_state):
        """
        Calculates Yaw, Pitch, Roll, updates state, and renders 3D HUD vectors.
        """
        h, w, c = frame.shape
        is_violation = False

        if not face_landmarks:
            self.violation_frame_counter = 0
            self.is_looking_away = False
            return False

        # Extract 2D locations of key landmarks
        # MediaPipe Face Mesh landmark indices:
        # 1: Nose tip
        # 152: Chin
        # 33: Left eye outer corner
        # 263: Right eye outer corner
        # 61: Left mouth corner
        # 291: Right mouth corner
        landmarks = face_landmarks.landmark
        
        image_points = np.array([
            (landmarks[1].x * w, landmarks[1].y * h),
            (landmarks[152].x * w, landmarks[152].y * h),
            (landmarks[33].x * w, landmarks[33].y * h),
            (landmarks[263].x * w, landmarks[263].y * h),
            (landmarks[61].x * w, landmarks[61].y * h),
            (landmarks[291].x * w, landmarks[291].y * h)
        ], dtype=np.float32)

        # Camera Intrinsic Matrix estimation (no calibration assumption)
        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)

        dist_coeffs = np.zeros((4, 1)) # Assume no lens distortion

        # Estimate pose using solvePnP
        success, rvec, tvec = cv2.solvePnP(
            self.model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            # 1. Compute Euler angles (Pitch, Yaw, Roll)
            rmat, _ = cv2.Rodrigues(rvec)
            
            # Decompose rotation matrix
            sy = np.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
            singular = sy < 1e-6

            if not singular:
                x = np.arctan2(rmat[2, 1], rmat[2, 2])
                y = np.arctan2(-rmat[2, 0], sy)
                z = np.arctan2(rmat[1, 0], rmat[0, 0])
            else:
                x = np.arctan2(-rmat[1, 2], rmat[1, 1])
                y = np.arctan2(-rmat[2, 0], sy)
                z = 0

            # Convert to degrees
            pitch = np.degrees(x)
            yaw = np.degrees(y)
            roll = np.degrees(z)

            # Adjust orientation directions depending on mirror setups
            # Standard: yaw is left/right, pitch is up/down
            raw_yaw = float(yaw)
            raw_pitch = float(pitch)
            raw_roll = float(roll)

            # --- Calibration Logic ---
            if not proctor_state.is_calibrated:
                proctor_state.yaw_history.append(raw_yaw)
                proctor_state.pitch_history.append(raw_pitch)
                proctor_state.roll_history.append(raw_roll)
                
                # Expose raw values for displaying during calibration
                proctor_state.current_yaw = raw_yaw
                proctor_state.current_pitch = raw_pitch
                proctor_state.current_roll = raw_roll
                proctor_state.current_pose_direction = "CALIBRATING..."
                
                # Draw standard focused 3D Z-axis line pointing directly out from the nose
                nose_end_point3D = np.array([(0.0, 0.0, 300.0)], dtype=np.float32)
                nose_end_point2D, _ = cv2.projectPoints(
                    nose_end_point3D, rvec, tvec, camera_matrix, dist_coeffs
                )
                p1 = (int(image_points[0][0]), int(image_points[0][1]))
                p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))
                cv2.line(frame, p1, p2, NEON_CYAN, 2, cv2.LINE_AA)
                cv2.circle(frame, p1, 4, NEON_YELLOW, -1)
                
                # Return no violation during calibration
                return False
            
            # Subtract baseline if calibrated
            yaw_deg = raw_yaw - proctor_state.baseline_yaw
            pitch_deg = raw_pitch - proctor_state.baseline_pitch
            roll_deg = raw_roll - proctor_state.baseline_roll

            # Save calibrated telemetry to proctor state
            proctor_state.current_yaw = yaw_deg
            proctor_state.current_pitch = pitch_deg
            proctor_state.current_roll = roll_deg

            # --- 2. Direction Classification & Alert Detection ---
            is_distracted = False
            look_direction = "FOCUSED"
            
            if yaw_deg > self.yaw_threshold:
                look_direction = "LOOKING LEFT"
                is_distracted = True
            elif yaw_deg < -self.yaw_threshold:
                look_direction = "LOOKING RIGHT"
                is_distracted = True
            elif pitch_deg > self.pitch_threshold:
                look_direction = "LOOKING DOWN"
                is_distracted = True
            elif pitch_deg < -self.pitch_threshold:
                look_direction = "LOOKING UP"
                is_distracted = True

            proctor_state.current_pose_direction = look_direction

            # Debouncing logic to filter out rapid glances
            if is_distracted:
                self.violation_frame_counter += 1
                if self.violation_frame_counter >= self.consecutive_frame_alert:
                    self.is_looking_away = True
                    # Trigger alert (Impact 15 points)
                    proctor_state.trigger_violation("Looking Away", 0.08, frame_to_save=frame)
                    is_violation = True
            else:
                # Cool-down counter when student focuses back
                self.violation_frame_counter = max(0, self.violation_frame_counter - 2)
                if self.violation_frame_counter == 0:
                    self.is_looking_away = False

            # --- 3. UI Visualization Overlay ---
            # Project a 3D Z-axis line pointing directly out from the nose
            nose_end_point3D = np.array([(0.0, 0.0, 300.0)], dtype=np.float32)
            nose_end_point2D, _ = cv2.projectPoints(
                nose_end_point3D, rvec, tvec, camera_matrix, dist_coeffs
            )
            
            p1 = (int(image_points[0][0]), int(image_points[0][1]))
            p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))
            
            # Cyber HUD projection vector (Green/Cyan when focused, Red/Yellow when distracted)
            vector_color = NEON_RED if is_distracted else NEON_CYAN
            cv2.line(frame, p1, p2, vector_color, 2, cv2.LINE_AA)
            cv2.circle(frame, p1, 4, NEON_YELLOW, -1) # Nose anchor dot

            # Draw status label above the bounding box
            x_left = int(min(image_points[:, 0]))
            y_top = int(min(image_points[:, 1]))
            
            status_color = NEON_RED if is_distracted else NEON_CYAN
            cv2.putText(frame, f"POSE: {look_direction}", (x_left, y_top - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, status_color, 1, cv2.LINE_AA)

        return is_violation
