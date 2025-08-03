import cv2
import numpy as np
from filterpy.kalman import KalmanFilter
from ultralytics import YOLO
import os
import time

class DroneTracker:
    def __init__(self, bbox, tracker_id):
        self.kalman = KalmanFilter(dim_x=7, dim_z=4)
        self.kalman.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])
        self.kalman.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        self.kalman.Q *= 0.05
        self.kalman.R *= 5
        self.kalman.x[:4] = np.reshape(bbox, (4, 1))

        self.tracker_id = tracker_id
        self.hits = 1
        self.no_losses = 0
        self.age = 0

    def predict(self):
        self.kalman.predict()
        self.age += 1

    def update(self, bbox):
        self.kalman.update(np.reshape(bbox, (4, 1)))
        self.hits += 1
        self.no_losses = 0

    def get_state(self):
        return self.kalman.x[:4].flatten()

class DroneMultiObjectTracker:
    def __init__(self, max_lost=30, iou_threshold=0.3):
        self.tracks = []
        self.next_id = 1
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold

    def update(self, detections):
        for track in self.tracks:
            track.predict()

        updated_tracks = []
        for det in detections:
            bbox = det['bbox']
            matched = False

            for track in self.tracks:
                iou = self._calculate_iou(track.get_state(), bbox)
                if iou > self.iou_threshold:
                    track.update(bbox)
                    updated_tracks.append(track)
                    matched = True
                    break

            if not matched:
                new_track = DroneTracker(bbox, self.next_id)
                self.next_id += 1
                updated_tracks.append(new_track)

        self.tracks = [track for track in updated_tracks if track.no_losses < self.max_lost]
        return self.tracks

    def _calculate_iou(self, bbox1, bbox2):
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        return inter / float(area1 + area2 - inter)

def get_yolov8_detections(model, frame, conf_threshold=0.4):
    results = model(frame)[0]
    detections = []
    for box in results.boxes:
        conf = float(box.conf)
        if conf > conf_threshold:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({'bbox': [x1, y1, x2, y2], 'confidence': conf})
    return detections

def draw_tracks(frame, tracks):
    for track in tracks:
        bbox = track.get_state()
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f'ID: {track.tracker_id}', (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame

def main():
    model_path = r"C:\Users\vinoj\OneDrive\Documents\drone_full_data\runs\detect\train2\weights\best.pt"
    video_path = 'drone_video.mp4'

    if not os.path.exists(model_path):
        print("Model not found!")
        return

    model = YOLO(model_path)
    tracker = DroneMultiObjectTracker()

    cap = cv2.VideoCapture(video_path if os.path.exists(video_path) else 0)

    # Set resolution for webcam if using
    if not os.path.exists(video_path):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections = get_yolov8_detections(model, frame)
        tracks = tracker.update(detections)
        frame = draw_tracks(frame, tracks)

        # Resize for display (optional, e.g., to 960x540)
        display_frame = cv2.resize(frame, (960, 540))
        cv2.imshow("YOLOv8 Kalman Tracking", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
