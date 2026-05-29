import cv2
import os
import time
import numpy as np
from datetime import datetime

# Futuristic HUD Design Palette (BGR Format)
NEON_CYAN = (255, 230, 0)
NEON_BLUE = (255, 150, 0)
NEON_RED = (0, 0, 255)
NEON_GREEN = (0, 255, 0)
NEON_YELLOW = (0, 255, 255)
DARK_BG = (18, 18, 18)
WHITE = (255, 255, 255)
GRAY = (120, 120, 120)

def draw_transparent_panel(img, pt1, pt2, bg_color=DARK_BG, alpha=0.6, border_color=NEON_CYAN, border_thickness=1):
    """Draws a semi-transparent panel with a glowing cyber border."""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Crop the region and blend with background color
    sub_img = img[y1:y2, x1:x2]
    rect_img = np.full(sub_img.shape, bg_color, dtype=np.uint8)
    res = cv2.addWeighted(sub_img, 1 - alpha, rect_img, alpha, 0)
    img[y1:y2, x1:x2] = res
    
    # Draw border if specified
    if border_thickness > 0:
        cv2.rectangle(img, pt1, pt2, border_color, border_thickness)

def draw_cyber_corners(img, x, y, w, h, color=NEON_CYAN, thickness=2, length=15):
    """Draws sleek camera viewfinder-like HUD corners."""
    # Top-Left
    cv2.line(img, (x, y), (x + length, y), color, thickness)
    cv2.line(img, (x, y), (x, y + length), color, thickness)
    # Top-Right
    cv2.line(img, (x + w, y), (x + w - length, y), color, thickness)
    cv2.line(img, (x + w, y), (x + w, y + length), color, thickness)
    # Bottom-Left
    cv2.line(img, (x, y + h), (x + length, y + h), color, thickness)
    cv2.line(img, (x, y + h), (x, y + h - length), color, thickness)
    # Bottom-Right
    cv2.line(img, (x + w, y + h), (x + w - length, y + h), color, thickness)
    cv2.line(img, (x + w, y + h), (x + w, y + h - length), color, thickness)

def draw_cyber_text(img, text, position, font_scale=0.45, color=WHITE, thickness=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    """Draws highly legible clean HUD text."""
    cv2.putText(img, str(text), position, font, font_scale, color, thickness, cv2.LINE_AA)

def draw_progress_bar(img, pt1, pt2, progress_percentage, bar_color=NEON_CYAN, bg_color=(40, 40, 40)):
    """Draws a professional, futuristic metrics progress bar."""
    x1, y1 = pt1
    x2, y2 = pt2
    w = x2 - x1
    h = y2 - y1
    
    # Background bar
    cv2.rectangle(img, pt1, pt2, bg_color, -1)
    
    # Filled bar
    fill_w = int(w * (progress_percentage / 100.0))
    fill_w = max(0, min(fill_w, w))
    
    if fill_w > 0:
        cv2.rectangle(img, pt1, (x1 + fill_w, y2), bar_color, -1)
    
    # Cyber outer frame
    cv2.rectangle(img, pt1, pt2, GRAY, 1)

class ProctorState:
    """Manages proctor state, logging, scores, screenshots, and alert cooling."""
    def __init__(self, workspace_path="d:\\opencv\\AI_Proctoring_System"):
        self.workspace_path = workspace_path
        self.screenshots_dir = os.path.join(workspace_path, "screenshots")
        self.log_path = os.path.join(workspace_path, "violations.txt")
        
        # Create directories if they do not exist
        os.makedirs(self.screenshots_dir, exist_ok=True)
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w") as f:
                f.write(f"--- EyeQ AI Proctoring Session Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")
        
        # Analytics Scores
        self.attention_score = 100.0   # Decays on distraction, recovers on focus
        self.cheat_score = 0.0          # Dynamic cheating probability (0 - 100%)
        self.violation_counts = {
            "Face Missing": 0,
            "Multiple Persons": 0,
            "Looking Away": 0,
            "Eyes Off-Screen": 0,
            "Mobile Phone Detected": 0,
            "Suspicious Object": 0
        }
        
        # Cooldown management for logs and screenshots (to prevent frame-by-frame spam)
        self.last_log_time = {}
        self.cooldown_seconds = 5.0
        
        # Warning activation markers (for drawing alerts on-screen for a short time)
        self.active_alerts = {}
        self.alert_display_duration = 3.0 # Display warning for at least 3 seconds
        
        # Session start
        self.start_time = time.time()
        self.recent_logs = []  # Keep last 4 logs to display inside HUD
        self._load_existing_logs()

        # Calibration Variables
        self.is_calibrated = False
        self.calibration_frames = 0
        self.calibration_limit = 45 # about 1.5 seconds of tracking
        self.yaw_history = []
        self.pitch_history = []
        self.roll_history = []
        self.gaze_history = []
        
        self.baseline_yaw = 0.0
        self.baseline_pitch = 0.0
        self.baseline_roll = 0.0
        self.baseline_gaze_ratio = 0.5
        
        # Telemetry Cache
        self.current_yaw = 0.0
        self.current_pitch = 0.0
        self.current_roll = 0.0
        self.current_gaze = "CALIBRATING..."
        self.current_ear = 0.0

    def _load_existing_logs(self):
        """Loads recent logs from file if any exist."""
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, "r") as f:
                    lines = f.readlines()
                    # Filter for actual timestamped violation lines
                    violation_lines = [l.strip() for l in lines if l.startswith("[")]
                    self.recent_logs = violation_lines[-4:]
            except Exception:
                self.recent_logs = []

    def get_session_duration_str(self):
        """Returns formatted hours:minutes:seconds of the session."""
        elapsed = int(time.time() - self.start_time)
        hrs = elapsed // 3600
        mins = (elapsed % 3600) // 60
        secs = elapsed % 60
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"

    def trigger_violation(self, violation_type, severity_impact, frame_to_save=None):
        """
        Triggers a violation event. Handles logic scoring, anti-spam, 
        logging to violations.txt, and capturing screenshots.
        """
        current_time = time.time()
        timestamp_str = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp_str}] {violation_type}"
        
        # 1. Update active alerts tracker (kept on screen for alert_display_duration)
        self.active_alerts[violation_type] = current_time
        
        # 2. Check anti-spam cooldown for logging, screenshots, and suspicion score increase
        last_triggered = self.last_log_time.get(violation_type, 0.0)
        if (current_time - last_triggered) >= self.cooldown_seconds:
            # Update cooldown timer
            self.last_log_time[violation_type] = current_time
            self.violation_counts[violation_type] += 1
            
            # Update suspicion scores only once per unique event (severity_impact * 100 to map to 0-100% scale)
            self.cheat_score = min(100.0, self.cheat_score + (severity_impact * 100.0))
            
            # Log to violations.txt
            try:
                with open(self.log_path, "a") as f:
                    f.write(f"{log_entry}\n")
            except Exception as e:
                print(f"Error writing to log file: {e}")
                
            # Add to local list for overlay display
            self.recent_logs.append(log_entry)
            if len(self.recent_logs) > 4:
                self.recent_logs.pop(0)
                
            # Capture and save screenshot if frame is provided
            if frame_to_save is not None:
                filename = f"violation_{datetime.now().strftime('%H_%M_%S')}_{violation_type.lower().replace(' ', '_')}.jpg"
                save_path = os.path.join(self.screenshots_dir, filename)
                try:
                    cv2.imwrite(save_path, frame_to_save)
                    print(f"[EyeQ AI Alert] Violation Captured: {save_path}")
                except Exception as e:
                    print(f"Error writing screenshot: {e}")
            return True
        return False

    def update_scores_smoothly(self, is_any_active_violation):
        """
        Increases or decays scores smoothly based on current state.
        Runs once per frame in the main execution loop.
        """
        # If no major active violations, decay the cheating probability slowly
        if not is_any_active_violation:
            self.cheat_score = max(0.0, self.cheat_score - 0.05) # Decays back down
            self.attention_score = min(100.0, self.attention_score + 0.1) # Recovers
        else:
            self.attention_score = max(0.0, self.attention_score - 0.3) # Fast drop on distraction

    def get_risk_level(self):
        """Computes current risk level based on the cheating probability."""
        if self.cheat_score < 30.0:
            return "LOW", NEON_GREEN
        elif self.cheat_score < 65.0:
            return "MEDIUM", NEON_YELLOW
        else:
            return "HIGH", NEON_RED

    def draw_hud(self, img, fps):
        """
        Renders the complete futuristic cyberpunk HUD on the camera frame.
        Draws panels, dynamic timers, attention indices, and warning logs.
        """
        h, w, c = img.shape
        
        # --- 1. Top Bar Banner ---
        draw_transparent_panel(img, (0, 0), (w, 35), bg_color=DARK_BG, alpha=0.75, border_thickness=0)
        cv2.line(img, (0, 35), (w, 35), NEON_CYAN, 1)
        
        draw_cyber_text(img, "EYEQ AI // SMART PROCTORING SURVEILLANCE", (15, 23), font_scale=0.5, color=NEON_CYAN, thickness=2)
        
        # Session timer and active indicator
        timer_str = f"SESSION: {self.get_session_duration_str()}"
        draw_cyber_text(img, timer_str, (w - 280, 23), font_scale=0.45, color=WHITE, thickness=1)
        
        # Blinking red dot for recording status
        dot_color = NEON_RED if int(time.time()) % 2 == 0 else GRAY
        cv2.circle(img, (w - 30, 20), 4, dot_color, -1)
        draw_cyber_text(img, "REC", (w - 20, 24), font_scale=0.35, color=dot_color, thickness=1)
        
        # --- 2. Camera Viewfinder Corners (Entire Frame) ---
        draw_cyber_corners(img, 10, 45, w - 280, h - 175, color=NEON_BLUE, thickness=1, length=20)
        
        # --- 3. Right Sidebar Control Panel (Telemetry & Scores) ---
        sidebar_x = w - 260
        draw_transparent_panel(img, (sidebar_x, 45), (w - 10, h - 10), bg_color=DARK_BG, alpha=0.7, border_color=NEON_CYAN, border_thickness=1)
        
        # Panel Title
        draw_cyber_text(img, "AI STATUS MONITOR", (sidebar_x + 15, 70), font_scale=0.45, color=NEON_CYAN, thickness=2)
        cv2.line(img, (sidebar_x + 15, 77), (sidebar_x + 235, 77), GRAY, 1)
        
        # Telemetry Labels
        status_text = "SURVEILLANCE ACTIVE"
        draw_cyber_text(img, "SYSTEM CORE:", (sidebar_x + 15, 105), font_scale=0.4, color=GRAY, thickness=1)
        draw_cyber_text(img, status_text, (sidebar_x + 115, 105), font_scale=0.4, color=NEON_GREEN, thickness=2)
        
        draw_cyber_text(img, "PIPELINE FPS:", (sidebar_x + 15, 125), font_scale=0.4, color=GRAY, thickness=1)
        draw_cyber_text(img, f"{fps:.1f} FPS", (sidebar_x + 115, 125), font_scale=0.4, color=NEON_CYAN, thickness=1)
        
        # Attention Score widget
        draw_cyber_text(img, "ATTENTION LEVEL:", (sidebar_x + 15, 155), font_scale=0.4, color=GRAY, thickness=1)
        draw_cyber_text(img, f"{self.attention_score:.1f}%", (sidebar_x + 180, 155), font_scale=0.4, color=NEON_BLUE if self.attention_score > 60 else NEON_RED, thickness=1)
        draw_progress_bar(img, (sidebar_x + 15, 165), (sidebar_x + 235, 172), self.attention_score, bar_color=NEON_BLUE)
        
        # Cheating Probability widget
        risk_name, risk_color = self.get_risk_level()
        draw_cyber_text(img, "CHEAT SUSPICION:", (sidebar_x + 15, 205), font_scale=0.4, color=GRAY, thickness=1)
        draw_cyber_text(img, f"{self.cheat_score:.1f}%", (sidebar_x + 180, 205), font_scale=0.4, color=risk_color, thickness=2)
        draw_progress_bar(img, (sidebar_x + 15, 215), (sidebar_x + 235, 222), self.cheat_score, bar_color=risk_color)
        
        draw_cyber_text(img, "RISK PROFILE:", (sidebar_x + 15, 245), font_scale=0.4, color=GRAY, thickness=1)
        draw_cyber_text(img, risk_name, (sidebar_x + 115, 245), font_scale=0.45, color=risk_color, thickness=2)
        
        # Violation Counter
        draw_cyber_text(img, "VIOLATION DIRECTORY", (sidebar_x + 15, 290), font_scale=0.45, color=NEON_CYAN, thickness=2)
        cv2.line(img, (sidebar_x + 15, 297), (sidebar_x + 235, 297), GRAY, 1)
        
        v_y = 320
        total_violations_registered = 0
        for v_type, v_count in self.violation_counts.items():
            total_violations_registered += v_count
            v_color = WHITE if v_count == 0 else NEON_RED
            draw_cyber_text(img, f"{v_type}:", (sidebar_x + 15, v_y), font_scale=0.35, color=GRAY, thickness=1)
            draw_cyber_text(img, str(v_count), (sidebar_x + 200, v_y), font_scale=0.35, color=v_color, thickness=1 if v_count == 0 else 2)
            v_y += 20
            
        draw_cyber_text(img, f"TOTAL EVENTS: {total_violations_registered}", (sidebar_x + 15, v_y + 10), font_scale=0.4, color=NEON_YELLOW if total_violations_registered > 0 else GRAY, thickness=1)
        
        # --- 3b. Real-time Face Telemetry Panel in Sidebar ---
        draw_cyber_text(img, "FACE TELEMETRY", (sidebar_x + 15, v_y + 35), font_scale=0.45, color=NEON_CYAN, thickness=2)
        cv2.line(img, (sidebar_x + 15, v_y + 42), (sidebar_x + 235, v_y + 42), GRAY, 1)
        
        tele_y = v_y + 60
        yaw_val = getattr(self, "current_yaw", 0.0)
        pitch_val = getattr(self, "current_pitch", 0.0)
        roll_val = getattr(self, "current_roll", 0.0)
        gaze_val = getattr(self, "current_gaze", "N/A")
        ear_val = getattr(self, "current_ear", 0.0)
        calib_status = "OK" if getattr(self, "is_calibrated", False) else "CALIBRATING"
        calib_color = NEON_CYAN if getattr(self, "is_calibrated", False) else NEON_YELLOW
        
        draw_cyber_text(img, f"YAW/PIT/ROL:", (sidebar_x + 15, tele_y), font_scale=0.35, color=GRAY, thickness=1)
        draw_cyber_text(img, f"{yaw_val:+.1f} / {pitch_val:+.1f} / {roll_val:+.1f}", (sidebar_x + 105, tele_y), font_scale=0.35, color=NEON_YELLOW, thickness=1)
        
        draw_cyber_text(img, f"GAZE:", (sidebar_x + 15, tele_y + 20), font_scale=0.35, color=GRAY, thickness=1)
        draw_cyber_text(img, f"{gaze_val}", (sidebar_x + 105, tele_y + 20), font_scale=0.35, color=NEON_CYAN if gaze_val == "CENTERED" else NEON_RED, thickness=1 if gaze_val == "CENTERED" else 2)
        
        draw_cyber_text(img, f"EYE APERTURE:", (sidebar_x + 15, tele_y + 40), font_scale=0.35, color=GRAY, thickness=1)
        draw_cyber_text(img, f"{ear_val:.2f}", (sidebar_x + 105, tele_y + 40), font_scale=0.35, color=NEON_CYAN, thickness=1)
        
        draw_cyber_text(img, f"CALIB STATE:", (sidebar_x + 15, tele_y + 60), font_scale=0.35, color=GRAY, thickness=1)
        draw_cyber_text(img, f"{calib_status}", (sidebar_x + 105, tele_y + 60), font_scale=0.35, color=calib_color, thickness=2)

        # --- 4. Bottom Panel (Real-Time Terminal Console logs) ---
        bottom_y = h - 120
        draw_transparent_panel(img, (10, bottom_y), (w - 280, h - 10), bg_color=DARK_BG, alpha=0.7, border_color=NEON_BLUE, border_thickness=1)
        
        # Console Title
        draw_cyber_text(img, "> REALTIME VIOLATION STREAM", (25, bottom_y + 20), font_scale=0.4, color=NEON_BLUE, thickness=2)
        
        # Render last 4 logs
        log_y = bottom_y + 40
        if not self.recent_logs:
            draw_cyber_text(img, "SYSTEM STATUS NOMINAL. NO VIOLATIONS RECORDED.", (25, log_y + 20), font_scale=0.35, color=NEON_GREEN, thickness=1)
        else:
            for log_str in self.recent_logs:
                # Add terminal-style prefix
                draw_cyber_text(img, f"CRITICAL - {log_str}", (25, log_y), font_scale=0.35, color=NEON_RED, thickness=1)
                log_y += 18
                
        # --- 5. Floating Warning Banner (if alerts are active) ---
        current_time = time.time()
        active_alerts_list = []
        
        for alert_type, triggered_time in list(self.active_alerts.items()):
            if current_time - triggered_time < self.alert_display_duration:
                active_alerts_list.append(alert_type.upper())
            else:
                # Delete expired alert
                self.active_alerts.pop(alert_type, None)
                
        if active_alerts_list:
            # Draw a bright glowing alert bar right in the top-center
            alert_msg = f"!!! WARNING: {', '.join(active_alerts_list)} !!!"
            # Centered text calculations
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 2
            text_size = cv2.getTextSize(alert_msg, font, font_scale, thickness)[0]
            
            box_w = text_size[0] + 40
            box_h = text_size[1] + 16
            
            box_x1 = (w - 280 - box_w) // 2
            box_x1 = max(10, box_x1)
            box_y1 = 50
            
            # Bright Red alert panel
            draw_transparent_panel(img, (box_x1, box_y1), (box_x1 + box_w, box_y1 + box_h), bg_color=(0, 0, 100), alpha=0.85, border_color=NEON_RED, border_thickness=2)
            
            # Pulse glow text
            text_x = box_x1 + 20
            text_y = box_y1 + 20 + text_size[1]//2
            draw_cyber_text(img, alert_msg, (text_x, text_y), font_scale=font_scale, color=NEON_RED, thickness=thickness)

        # --- 6. Calibration Overlay Bar ---
        if not getattr(self, "is_calibrated", False):
            calib_pct = int((self.calibration_frames * 100) / self.calibration_limit)
            calib_pct = min(100, max(0, calib_pct))
            calib_msg = f"SYSTEM CALIBRATING: LOOK STRAIGHT AT SCREEN [{calib_pct}%]"
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 2
            text_size = cv2.getTextSize(calib_msg, font, font_scale, thickness)[0]
            
            box_w = text_size[0] + 40
            box_h = text_size[1] + 16
            box_x = (w - 280 - box_w) // 2
            box_x = max(10, box_x)
            box_y = h // 2 - 30
            
            # Glowing amber panel
            draw_transparent_panel(img, (box_x, box_y), (box_x + box_w, box_y + box_h), bg_color=(0, 45, 60), alpha=0.85, border_color=NEON_YELLOW, border_thickness=2)
            
            draw_cyber_text(img, calib_msg, (box_x + 20, box_y + 20 + text_size[1]//2), font_scale=font_scale, color=NEON_YELLOW, thickness=thickness)
