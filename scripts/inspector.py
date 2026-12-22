import argparse
import sys
from collections import deque
from pathlib import Path
from ultralytics import YOLO
import cv2


parser = argparse.ArgumentParser()
parser.add_argument("--video", type=Path, required=True)
parser.add_argument("--weights", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--motion-threshold", type=float, default=8.0)
parser.add_argument("--cls-threshold", type=float, default=0.6)
args = parser.parse_args()

model = YOLO(str(args.weights))
lane_end_idx = None
for idx, name in model.names.items():
    if name == "lane_end":
        lane_end_idx = idx
        break

if lane_end_idx is None:
    print("Lane end not found")
    sys.exit(1)

cap = cv2.VideoCapture(str(args.video))
if not cap.isOpened():
    print("Could not open video file")
    sys.exit(1)

writer = None

try:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        print("FPS is 0")
        sys.exit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.out), fourcc, fps, (width, height))

    window_motion = deque(maxlen=10)
    scores = []
    stopped_frames = 0
    prev_roi = None

    cls_window = deque(maxlen=5)
    yolo_end_frames = 0
    processed_frames = 0
    frame_idx = 0
    prev_alert = False
    alert_timestamps = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi = gray[height // 2 :, :]
        curr_roi = cv2.resize(roi, (320, 180))

        if prev_roi is None:
            prev_roi = curr_roi
            writer.write(frame)
            frame_idx += 1
            continue

        diff = cv2.absdiff(curr_roi, prev_roi)
        score = float(diff.mean())
        prev_roi = curr_roi

        window_motion.append(score)
        avg_motion = sum(window_motion) / len(window_motion)
        scores.append(avg_motion)

        is_stopped = avg_motion < args.motion_threshold

        if is_stopped:
            stopped_frames += 1

        results = model.predict(frame, device=0, verbose=False)
        end_prob = float(results[0].probs.data[lane_end_idx])
        cls_window.append(end_prob)
        avg_end_prob = sum(cls_window) / len(cls_window)
        is_visual_end = avg_end_prob >= args.cls_threshold

        if is_visual_end:
            yolo_end_frames += 1

        is_alert = is_visual_end or is_stopped

        if is_alert and not prev_alert:
            alert_timestamps.append(frame_idx / fps)

        prev_alert = is_alert
        processed_frames += 1

        line1_color = (0, 165, 255) if is_visual_end else (0, 255, 0)
        line2_color = (0, 0, 255) if is_stopped else (0, 255, 0)
        line3_color = (0, 0, 255) if is_alert else (0, 255, 0)
        line3_text = "ALERT: END / STOP" if is_alert else "STATUS: FARMING"

        cv2.putText(frame, f"YOLO lane_end: {avg_end_prob:.2f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, line1_color, 3)
        cv2.putText(frame, f"MOTION: {avg_motion:.2f}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2, line2_color, 3)
        cv2.putText(frame, f"{line3_text} {avg_end_prob:.2f}", (30, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.2, line3_color, 3)

        frame_idx += 1
        writer.write(frame)

    if processed_frames > 0:
        print(f"YOLO lane_end: {yolo_end_frames * 100 / processed_frames:.2f}%")
        print(f"STOPPED: {stopped_frames * 100 / processed_frames:.2f}%")
        print(f"ALERTS: {[round(t, 1) for t in alert_timestamps]}")
finally:
    cap.release()
    if writer is not None:
        writer.release()
