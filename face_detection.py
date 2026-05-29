import cv2
import numpy as np
from utils import draw_cyber_corners, draw_cyber_text, NEON_RED, NEON_CYAN

class FaceDetector:
    """
    Intelligent face tracking module that handles face presence, 
    multi-face violations, and draws beautiful face-tracking indicators.
    """
    def __init__(self, missing_frame_threshold=6):
        self.missing_frame_threshold = missing_frame_threshold
        self.missing_frames_counter = 0
        self.is_face_missing = False

    def process(self, frame, multi_face_landmarks, proctor_state):
        """
        Analyzes face landmark data to detect missing face or multiple people violations,
        and draws high-tech HUD overlays on the tracked faces.
        """
        h, w, c = frame.shape
        num_faces = len(multi_face_landmarks) if multi_face_landmarks else 0
        is_violation = False

        # --- 1. Face Presence Verification ---
        if num_faces == 0:
            self.missing_frames_counter += 1
            if self.missing_frames_counter >= self.missing_frame_threshold:
                self.is_face_missing = True
                # Trigger warning (impact 10 points)
                proctor_state.trigger_violation("Face Missing", 0.15, frame_to_save=frame)
                is_violation = True
        else:
            self.missing_frames_counter = 0
            self.is_face_missing = False

        # --- 2. Multiple Persons Detection ---
        if num_faces > 1:
            # Trigger warning (impact 50 points)
            proctor_state.trigger_violation("Multiple Persons", 0.40, frame_to_save=frame)
            is_violation = True

        # --- 3. UI Box Rendering for Each Tracked Face ---
        if num_faces > 0:
            for idx, face_landmarks in enumerate(multi_face_landmarks):
                # Calculate bounding box of the face landmarks
                x_coords = [lm.x * w for lm in face_landmarks.landmark]
                y_coords = [lm.y * h for lm in face_landmarks.landmark]
                
                x_min, x_max = int(min(x_coords)), int(max(x_coords))
                y_min, y_max = int(min(y_coords)), int(max(y_coords))
                
                # Add padding
                pad_w = int((x_max - x_min) * 0.15)
                pad_h = int((y_max - y_min) * 0.15)
                
                bx = max(0, x_min - pad_w)
                by = max(0, y_min - pad_h)
                bw = min(w - bx, (x_max - x_min) + 2 * pad_w)
                bh = min(h - by, (y_max - y_min) + 2 * pad_h)
                
                # Determine tracker color (Cyan for single person, Red for multiple)
                box_color = NEON_RED if num_faces > 1 else NEON_CYAN
                
                # Draw sleek glowing cyber borders and tracking text
                draw_cyber_corners(frame, bx, by, bw, bh, color=box_color, thickness=2, length=15)
                
                label = f"SUBJECT #{idx+1} [STABLE]" if num_faces == 1 else f"SUBJECT #{idx+1} [UNAUTHORIZED]"
                label_color = NEON_CYAN if num_faces == 1 else NEON_RED
                
                # Tiny overlay background for the tracking tag
                overlay = frame.copy()
                cv2.rectangle(overlay, (bx, by - 22), (bx + 160, by), (15, 15, 15), -1)
                cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
                
                cv2.rectangle(frame, (bx, by - 22), (bx + 160, by), box_color, 1)
                draw_cyber_text(frame, label, (bx + 10, by - 7), font_scale=0.35, color=label_color, thickness=1)

        # Draw red notification panel on screen if face is missing
        if self.is_face_missing:
            # Draw semi-transparent alert bar
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, h // 2 - 40), (w - 280, h // 2 + 10), (0, 0, 80), -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            
            # Glowing double borders
            cv2.rectangle(frame, (5, h // 2 - 40), (w - 285, h // 2 + 10), NEON_RED, 2)
            
            msg = "CORE ERROR: SUBJECT FACE NOT DETECTED"
            font = cv2.FONT_HERSHEY_SIMPLEX
            text_size = cv2.getTextSize(msg, font, 0.6, 2)[0]
            text_x = (w - 280 - text_size[0]) // 2
            draw_cyber_text(frame, msg, (text_x, h // 2 - 10), font_scale=0.6, color=NEON_RED, thickness=2)

        return is_violation
