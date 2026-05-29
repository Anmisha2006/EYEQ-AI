import cv2
import numpy as np
from utils import draw_cyber_text, NEON_RED, NEON_CYAN, NEON_YELLOW, WHITE

class EyeTracker:
    """
    Tracks eye movement, eye blinking (EAR), and pupil/gaze distraction.
    Generates real-time highlights and alerts when the student's gaze drifts.
    """
    def __init__(self, ear_threshold=0.18, drowsiness_frame_alert=75, gaze_debounce_frames=25):
        self.ear_threshold = ear_threshold
        self.drowsiness_frame_alert = drowsiness_frame_alert
        self.gaze_debounce_frames = gaze_debounce_frames
        
        # Blinking and drowsiness counters
        self.drowsy_frames = 0
        self.is_drowsy = False
        
        # Gaze distraction counters
        self.distracted_gaze_frames = 0
        self.is_gaze_distracted = False

        # Key eye landmark indices in MediaPipe FaceMesh
        # Left Eye (contour & corners)
        self.left_eye_indices = [33, 160, 158, 133, 153, 144]
        # Right Eye (contour & corners)
        self.right_eye_indices = [362, 385, 387, 263, 373, 380]
        
        # Iris Centers (468 = Left, 472 = Right)
        self.left_iris_center = 468
        self.right_iris_center = 472

    def _get_eye_points(self, landmarks, indices, w, h):
        """Helper to get a list of 2D points in pixels for a given list of indices."""
        return np.array([(landmarks[idx].x * w, landmarks[idx].y * h) for idx in indices], dtype=np.float32)

    def _calculate_ear(self, eye_pts):
        """Computes the Eye Aspect Ratio (EAR) based on eyelid vertical/horizontal distances."""
        # Vertical distances: ||p2 - p6|| and ||p3 - p5||
        d_v1 = np.linalg.norm(eye_pts[1] - eye_pts[5])
        d_v2 = np.linalg.norm(eye_pts[2] - eye_pts[4])
        # Horizontal distance: ||p1 - p4||
        d_h = np.linalg.norm(eye_pts[0] - eye_pts[3])
        
        ear = (d_v1 + d_v2) / (2.0 * d_h + 1e-6)
        return ear

    def process(self, frame, face_landmarks, proctor_state):
        """
        Processes eye landmarks, calculates EAR and Gaze Ratio, draws iris tracks, 
        and updates proctoring states.
        """
        h, w, c = frame.shape
        is_violation = False

        if not face_landmarks:
            self.drowsy_frames = 0
            self.distracted_gaze_frames = 0
            return False

        landmarks = face_landmarks.landmark
        
        # --- 1. Fetch Eye & Iris Points ---
        left_eye_pts = self._get_eye_points(landmarks, self.left_eye_indices, w, h)
        right_eye_pts = self._get_eye_points(landmarks, self.right_eye_indices, w, h)
        
        # --- 2. Calculate Eye Aspect Ratio (EAR) ---
        left_ear = self._calculate_ear(left_eye_pts)
        right_ear = self._calculate_ear(right_eye_pts)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Blink/Drowsiness validation
        if avg_ear < self.ear_threshold:
            self.drowsy_frames += 1
            if self.drowsy_frames >= self.drowsiness_frame_alert:
                self.is_drowsy = True
                proctor_state.trigger_violation("Eyes Off-Screen", 0.05, frame_to_save=frame)
                is_violation = True
        else:
            self.drowsy_frames = max(0, self.drowsy_frames - 3)
            if self.drowsy_frames == 0:
                self.is_drowsy = False

        # --- 3. Compute Precise Gaze Direction ---
        # We check if iris coordinates (indices 468 to 477) are present in the mesh
        has_iris = len(landmarks) > self.left_iris_center and len(landmarks) > self.right_iris_center
        
        gaze_direction = "CENTERED"
        is_gaze_distracted_now = False

        if has_iris:
            left_iris = np.array([landmarks[self.left_iris_center].x * w, landmarks[self.left_iris_center].y * h])
            right_iris = np.array([landmarks[self.right_iris_center].x * w, landmarks[self.right_iris_center].y * h])
            
            # Left Eye: Corner 33 (Outer, Left), Corner 133 (Inner, Right)
            lx_outer, ly_outer = left_eye_pts[0]
            lx_inner, ly_inner = left_eye_pts[3]
            
            # Left Eye horizontal ratio: distance from iris to outer corner divided by eye width
            left_width = np.linalg.norm(left_eye_pts[0] - left_eye_pts[3])
            left_dist_to_outer = np.linalg.norm(left_iris - left_eye_pts[0])
            left_gaze_ratio = left_dist_to_outer / (left_width + 1e-6)
            
            # Right Eye: Corner 362 (Inner, Left), Corner 263 (Outer, Right)
            rx_inner, ry_inner = right_eye_pts[0]
            rx_outer, ry_outer = right_eye_pts[3]
            
            # Right Eye horizontal ratio: distance from iris to inner corner divided by eye width
            right_width = np.linalg.norm(right_eye_pts[0] - right_eye_pts[3])
            right_dist_to_inner = np.linalg.norm(right_iris - right_eye_pts[0])
            right_gaze_ratio = right_dist_to_inner / (right_width + 1e-6)
            
            avg_gaze_ratio = (left_gaze_ratio + right_gaze_ratio) / 2.0
            
            # --- Calibration Logic ---
            if not proctor_state.is_calibrated:
                proctor_state.gaze_history.append(avg_gaze_ratio)
                
                # Expose raw gaze and EAR during calibration
                proctor_state.current_gaze = "CALIBRATING..."
                proctor_state.current_ear = avg_ear
                
                # Draw precise eye contour circles
                for pt in left_eye_pts:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 1, NEON_CYAN, -1)
                for pt in right_eye_pts:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 1, NEON_CYAN, -1)
                
                # Draw standard centered iris indicators during calibration
                cv2.circle(frame, (int(left_iris[0]), int(left_iris[1])), 2, NEON_YELLOW, -1)
                cv2.circle(frame, (int(right_iris[0]), int(right_iris[1])), 2, NEON_YELLOW, -1)
                cv2.circle(frame, (int(left_iris[0]), int(left_iris[1])), 6, NEON_YELLOW, 1)
                cv2.circle(frame, (int(right_iris[0]), int(right_iris[1])), 6, NEON_YELLOW, 1)
                
                # Return no violation during calibration
                return False
            
            # Adjust gaze ratio relative to baseline (shift so baseline corresponds to 0.50)
            adjusted_gaze_ratio = avg_gaze_ratio - (proctor_state.baseline_gaze_ratio - 0.5)
            
            # Save calibrated eye telemetry to proctor state
            proctor_state.current_ear = avg_ear
            
            # Gaze classification based on adjusted ratio:
            # Looking left: iris shifts toward left corner (ratio is small)
            # Looking right: iris shifts toward right corner (ratio is large)
            if adjusted_gaze_ratio < 0.38:
                gaze_direction = "GAZE LEFT"
                is_gaze_distracted_now = True
            elif adjusted_gaze_ratio > 0.62:
                gaze_direction = "GAZE RIGHT"
                is_gaze_distracted_now = True
                
            proctor_state.current_gaze = gaze_direction

            # --- 4. HUD Visualization Drawing ---
            # Draw precise eye contour circles
            for pt in left_eye_pts:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 1, NEON_CYAN, -1)
            for pt in right_eye_pts:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 1, NEON_CYAN, -1)
                
            # Draw iris crosshair and pointer
            color_iris = NEON_RED if is_gaze_distracted_now else NEON_YELLOW
            cv2.circle(frame, (int(left_iris[0]), int(left_iris[1])), 2, color_iris, -1)
            cv2.circle(frame, (int(right_iris[0]), int(right_iris[1])), 2, color_iris, -1)
            
            # Crosshair HUD circle around iris
            cv2.circle(frame, (int(left_iris[0]), int(left_iris[1])), 6, color_iris, 1)
            cv2.circle(frame, (int(right_iris[0]), int(right_iris[1])), 6, color_iris, 1)
            
            # --- 5. Debounce Gaze Violations ---
            if is_gaze_distracted_now:
                self.distracted_gaze_frames += 1
                if self.distracted_gaze_frames >= self.gaze_debounce_frames:
                    self.is_gaze_distracted = True
                    # Trigger alert (Impact 15 points)
                    proctor_state.trigger_violation("Eyes Off-Screen", 0.08, frame_to_save=frame)
                    is_violation = True
            else:
                self.distracted_gaze_frames = max(0, self.distracted_gaze_frames - 2)
                if self.distracted_gaze_frames == 0:
                    self.is_gaze_distracted = False
                    
            # Render eye state text floating above eyelids
            x_left = int(min(left_eye_pts[:, 0]))
            y_top = int(min(left_eye_pts[:, 1]))
            
            status_color = NEON_RED if is_gaze_distracted_now else NEON_CYAN
            gaze_label = f"GAZE: {gaze_direction}" if not self.is_drowsy else "EYES CLOSED/DROWSY"
            cv2.putText(frame, gaze_label, (x_left, y_top - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, status_color, 1, cv2.LINE_AA)
        return is_violation
