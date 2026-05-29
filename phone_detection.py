import cv2
import os
import threading
import time
from ultralytics import YOLO
from utils import draw_cyber_corners, draw_cyber_text, NEON_RED, NEON_YELLOW, WHITE

class ThreadedYOLODetector:
    """
    Asynchronous, thread-safe YOLOv8 object detector optimized for CPU execution.
    Runs YOLOv8 Nano inference in a background thread to maintain high UI frame rates.
    """
    def __init__(self, model_name="models/yolov8n.pt", conf_threshold=0.45):
        # We put weights inside a models/ directory to keep the structure clean
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        
        # Ensure the target directory exists
        models_dir = os.path.dirname(os.path.abspath(self.model_name))
        os.makedirs(models_dir, exist_ok=True)
        
        self.model = None
        self.latest_frame = None
        self.detections = []
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.is_loaded = False

        # Phone detection debounce tracking
        self.phone_frame_counter = 0
        self.phone_debounce_threshold = 6 # must be detected in 6 consecutive frames (approx 200ms)

    def start(self):
        """Starts the background inference thread."""
        self.running = True
        self.thread = threading.Thread(target=self._run_inference, daemon=True)
        self.thread.start()

    def update_frame(self, frame):
        """Passes the latest camera frame thread-safely to the detector."""
        with self.lock:
            self.latest_frame = frame.copy()

    def get_detections(self):
        """Fetches the latest detected objects thread-safely."""
        with self.lock:
            return list(self.detections)

    def stop(self):
        """Stops the background execution loop and joins the thread."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.5)

    def _run_inference(self):
        """Main loop executed inside the thread."""
        # Initialize the model inside the thread (first-time execution will download yolov8n.pt)
        print("[EyeQ AI] Initializing YOLOv8 Model inside thread...")
        try:
            self.model = YOLO(self.model_name)
            self.is_loaded = True
            print("[EyeQ AI] YOLOv8 Model loaded successfully.")
        except Exception as e:
            print(f"[EyeQ AI] Error loading YOLOv8 Model: {e}")
            self.running = False
            return

        while self.running:
            frame_to_process = None
            with self.lock:
                if self.latest_frame is not None:
                    frame_to_process = self.latest_frame.copy()
                    # Reset after reading so we don't do redundant work
                    self.latest_frame = None

            if frame_to_process is not None:
                try:
                    # Run inference on CPU (verbose=False avoids console print spam)
                    # We pass a highly sensitive base threshold of 0.25 to catch objects in corners
                    results = self.model(frame_to_process, verbose=False, conf=0.25)[0]
                    
                    new_detections = []
                    h_img, w_img, _ = frame_to_process.shape
                    for box in results.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        
                        # Filter classes of interest with class-specific confidence thresholds:
                        # - Cell phone (67) is set to 0.25 for maximum sensitivity in center and corners
                        # - Book (73) & Laptop (63) are set to 0.38 to prevent background noise false positives
                        if cls_id in [63, 67, 73]:
                            is_valid = False
                            if cls_id == 67 and conf >= 0.25:
                                is_valid = True
                            elif cls_id in [63, 73] and conf >= 0.38:
                                is_valid = True
                                
                            if is_valid:
                                xyxy = box.xyxy[0].tolist() # coordinates [x1, y1, x2, y2]
                                # Clip bounding box coordinates to frame boundaries to prevent glitches in corners
                                x1 = max(0, min(int(xyxy[0]), w_img - 1))
                                y1 = max(0, min(int(xyxy[1]), h_img - 1))
                                x2 = max(0, min(int(xyxy[2]), w_img - 1))
                                y2 = max(0, min(int(xyxy[3]), h_img - 1))
                                
                                new_detections.append({
                                    'class_id': cls_id,
                                    'conf': conf,
                                    'bbox': [x1, y1, x2, y2],
                                    'name': results.names[cls_id]
                                })
                            
                    with self.lock:
                        self.detections = new_detections
                except Exception as e:
                    print(f"[EyeQ AI YOLO Thread Error] Inference failed: {e}")

            # Throttling delay (20 inferences per second max on CPU to prevent excessive CPU hogging)
            time.sleep(0.05)

    def process_and_draw(self, frame, proctor_state):
        """
        Draws glowing bounding boxes and labels around unauthorized items,
        and registers high-risk violations in the system state.
        """
        detections = self.get_detections()
        is_violation = False
        
        # If model is still loading in background thread, show small status indicator
        if not self.is_loaded:
            draw_cyber_text(frame, "YOLOv8 MODULE: LOADING...", (20, frame.shape[0] - 140), font_scale=0.35, color=NEON_YELLOW, thickness=1)
            return False

        # Debounce cell phone detections to filter out transient low-confidence false positives
        has_phone = any(det['class_id'] == 67 for det in detections)
        if has_phone:
            self.phone_frame_counter += 1
        else:
            self.phone_frame_counter = max(0, self.phone_frame_counter - 1)
            
        is_phone_confirmed = self.phone_frame_counter >= self.phone_debounce_threshold

        for det in detections:
            bbox = det['bbox']
            cls_id = det['class_id']
            conf = det['conf']
            name = det['name']
            
            x1, y1, x2, y2 = bbox
            w = x2 - x1
            h = y2 - y1
            
            # 1. Classify Suspicion & Impact
            if cls_id == 67: # Cell Phone (Major Violation, 40 points)
                # If not confirmed yet, draw a temporary yellow tracking corners indicator
                if not is_phone_confirmed:
                    draw_cyber_corners(frame, x1, y1, w, h, color=NEON_YELLOW, thickness=1, length=10)
                    draw_cyber_text(frame, "TRACKING CELL PHONE...", (x1 + 8, y1 - 6), font_scale=0.30, color=NEON_YELLOW, thickness=1)
                    continue
                
                violation_type = "Mobile Phone Detected"
                severity = 0.40
                box_color = NEON_RED
                label = f"WARNING: MOBILE PHONE [{conf*100:.0f}%]"
            elif cls_id == 73: # Book (Suspicious, 20 points)
                violation_type = "Suspicious Object"
                severity = 0.20
                box_color = NEON_YELLOW
                label = f"SUSPICIOUS: BOOK [{conf*100:.0f}%]"
            elif cls_id == 63: # Laptop (Major Violation, 25 points)
                # Ignore laptop if it is detected at the very bottom center of the frame (user's own device)
                if y2 > int(frame.shape[0] * 0.75):
                    continue
                violation_type = "Suspicious Object"
                severity = 0.25
                box_color = NEON_YELLOW
                label = f"SUSPICIOUS: LAPTOP [{conf*100:.0f}%]"
            else:
                continue

            # 2. Trigger active violation in state (only if calibrated)
            if proctor_state.is_calibrated:
                proctor_state.trigger_violation(violation_type, severity, frame_to_save=frame)
                is_violation = True
            
            # 3. Draw sleek glowing cyber boxes around object
            draw_cyber_corners(frame, x1, y1, w, h, color=box_color, thickness=2, length=12)
            
            # Semi-transparent label background
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1 - 20), (x1 + int(w * 0.95), y1), (15, 15, 15), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + int(w * 0.95), y1), box_color, 1)
            draw_cyber_text(frame, label, (x1 + 8, y1 - 6), font_scale=0.32, color=box_color, thickness=1)

        return is_violation
