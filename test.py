from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Optional, Dict, List
import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import threading
import time
import base64
import os
from dotenv import load_dotenv
from datetime import datetime

# Load environment variables
load_dotenv()
# No API key needed for this example, but you can add one if required

app = FastAPI(
    title="Webcam Object Detection API",
    description="API for object detection using YOLO and OpenCV on video streams",
    version="1.0.0"
)

# Pydantic model for request
class DetectionRequest(BaseModel):
    source: str  # Video source (e.g., "http://195.196.36.242/mjpg/video.mjpg" or file path)
    device: str = "cpu"  # Default to CPU, can be "cuda:0" for GPU if available
    visualize: bool = True
    track: bool = True
    person_only: bool = False
    vid_stride: int = 1  # Process every frame by default

# Pydantic model for response
class DetectionResponse(BaseModel):
    metadata: dict = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "status": "success",
        "version": "1.0.0"
    }
    data: dict = {
        "detections": List[dict],
        "frame_count": int,
        "person_count": int,
        "frame_image": Optional[str]  # Base64-encoded image if visualize is True
    }
    error: Optional[str] = None

# Utility function to open video source
def open_webcam(source: str):
    cap = cv2.VideoCapture(source)
    try:
        camera_fps = int(cap.get(cv2.CAP_PROP_FPS))
    except:
        print(f"Issue with camera fps, not able to access video capture object properly. Setting camera fps to 15.")
        camera_fps = 15
    if not cap.isOpened():
        print("Error: Could not open video source.")
        return None
    return cap, camera_fps

# Plotting class
class Plot:
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.5
        self.font_thickness = 1
        self.text_color = (255, 255, 255)  # White text
        self.bg_color = (100, 100, 100)  # Dark Grey background
        self.set_frame_text_size = False
        self.set_count_text_size = False
        self.text_size = None
        self.text_w = None
        self.text_h = None
        self.padding = 0

        self.get_text_size(f"Frame count: {10000}", type="frame")
        self.get_text_size(f"Person count: {10000}", type="person")

    def get_text_size(self, text, type="frame"):
        if type == "frame":
            self.text_size_f, _ = cv2.getTextSize(text, self.font, self.font_scale, self.font_thickness)
            self.set_frame_text_size = True
        else:
            self.text_size_p, _ = cv2.getTextSize(text, self.font, self.font_scale, self.font_thickness)
            self.set_count_text_size = True
            self.text_w = max(self.text_size_f[0], self.text_size_p[0])
            self.text_h = self.text_size_f[1] + self.text_size_p[1] + 10
            self.padding = 10
            self.x, self.y = self.padding, self.padding + self.text_size_f[1]

    def plot_stats(self, frame, frame_count, person_count):
        text1 = f"Person count: {person_count}"
        text2 = f"Frame count: {frame_count}"
        cv2.rectangle(frame, (self.x - 5, self.y - self.text_size_f[1] - 5),
                     (self.x + self.text_w + 10, self.y + self.text_size_p[1] + 10),
                     self.bg_color, -1)
        cv2.putText(frame, text1, (self.x, self.y), self.font, self.font_scale, self.text_color, self.font_thickness, cv2.LINE_AA)
        cv2.putText(frame, text2, (self.x, self.y + self.text_size_f[1] + 5), self.font, self.font_scale, self.text_color, self.font_thickness, cv2.LINE_AA)

# Detection class (adapted for FastAPI)
class Detection:
    def __init__(self, config):
        self.model = YOLO("yolov8m.pt")
        self.device = 'cuda:0' if config.device.lower() == 'gpu' else 'cpu'
        self.visualize = config.visualize
        self.conf = 0.3
        self.imgsz = 320
        self.classes = [0] if config.person_only else None  # Detect only 'Person' class if person_only is True
        self.source = config.source
        self.vid_stride = config.vid_stride
        self.track = config.track
        self.person_only = config.person_only
        self.unique_person = set()
        self.plot = Plot()
        self.frame_idx = 0

        # Open video source
        self.cap = cv2.VideoCapture(self.source)
        assert self.cap.isOpened(), f"❌ Failed to open video source {self.source}"

        # Get video properties
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30  # Default to 30 FPS

        print(f"🎥 Camera FPS: {self.fps}")

        # Frame storage
        self.frames_queue = deque(maxlen=2)
        self.lock = threading.Lock()
        self.last_processed_frame = 0

        # Start video thread
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        """Continuously grabs frames from the video source and updates queue."""
        frame_idx = 0
        print("🟢 Video thread started...")
        while True:  # Run indefinitely until stopped by API
            success, frame = self.cap.read()
            frame = cv2.resize(frame, (1024, 720))
            if not success:
                print("⚠️ Video source issue detected, resetting...")
                self.cap.release()
                time.sleep(1)
                self.cap = cv2.VideoCapture(self.source)
                continue
            frame_idx += 1
            if frame_idx % self.vid_stride == 0:
                with self.lock:
                    self.frames_queue.clear()
                    self.frames_queue.append((frame_idx, frame))
            time.sleep(0.01)  # Reduce CPU load

    def process_result(self, results):
        """Processes detection results."""
        detections = []
        for result in results:
            if result.boxes:
                for box in result.boxes:
                    xywhn = box.xywhn[0].cpu().numpy().tolist()
                    confidence = box.conf.item()
                    class_id = int(box.cls.item())
                    detection = {"box": xywhn, "confidence": confidence, "class_id": class_id}
                    if self.track:
                        track_id = box.id.int().cpu().tolist()
                        detection['track_ids'] = track_id
                        self.unique_person.add(track_id[0])
                    detections.append(detection)
            else:
                detections.append({"box": None, "confidence": None, "class_id": None})
        return detections

# Global detection instance (shared across requests)
detection_instance = None

@app.on_event("startup")
async def startup_event():
    global detection_instance
    config = DetectionRequest(source="http://195.196.36.242/mjpg/video.mjpg", device="cpu", visualize=True, track=True, person_only=False, vid_stride=10)
    detection_instance = Detection(config)

@app.on_event("shutdown")
async def shutdown_event():
    global detection_instance
    if detection_instance:
        detection_instance.running = False
        detection_instance.cap.release()
        cv2.destroyAllWindows()

@app.post("/detect", response_model=DetectionResponse)
async def detect_objects(request: DetectionRequest, background_tasks: BackgroundTasks):
    global detection_instance
    if not detection_instance:
        raise HTTPException(status_code=500, detail="Detection service not initialized.")

    try:
        with detection_instance.lock:
            if detection_instance.frames_queue:
                frame_idx, frame = detection_instance.frames_queue.popleft()
                if frame_idx == detection_instance.last_processed_frame:
                    return DetectionResponse(data={"detections": [], "frame_count": frame_idx, "person_count": len(detection_instance.unique_person)})
                detection_instance.last_processed_frame = frame_idx
            else:
                return DetectionResponse(data={"detections": [], "frame_count": 0, "person_count": 0})

        # Run YOLO inference
        if detection_instance.track:
            results = detection_instance.model.track(source=frame, conf=detection_instance.conf, iou=0.5,
                                                  tracker="bytetrack.yaml", classes=detection_instance.classes,
                                                  show=False, verbose=False)
        else:
            results = detection_instance.model.predict(source=frame, save=False, imgsz=detection_instance.imgsz,
                                                    conf=detection_instance.conf, classes=detection_instance.classes,
                                                    device=detection_instance.device, verbose=False)

        detections = detection_instance.process_result(results)
        annotated_frame = results[0].plot() if detection_instance.visualize else frame

        # Encode frame as base64 if visualize is True
        frame_image = None
        if detection_instance.visualize:
            _, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_image = base64.b64encode(buffer).decode('utf-8')

        return DetectionResponse(
            data={
                "detections": detections,
                "frame_count": frame_idx,
                "person_count": len(detection_instance.unique_person),
                "frame_image": frame_image
            }
        )
    except Exception as e:
        return DetectionResponse(
            metadata={"timestamp": datetime.utcnow().isoformat() + "Z", "status": "error", "version": "1.0.0"},
            data={},
            error=str(e)
        )

@app.get("/health")
async def health_check():
    """Check if the API is running."""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)