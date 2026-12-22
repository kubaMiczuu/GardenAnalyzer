import argparse
import sys
from collections import deque
from pathlib import Path

import cv2

parser = argparse.ArgumentParser()
parser.add_argument("--video", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--threshold", type=float, default=8.0)
args = parser.parse_args()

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

    window = deque(maxlen=10)
    scores = []
    stopped_frames = 0
    prev_roi = None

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
            continue

        diff = cv2.absdiff(curr_roi, prev_roi)
        score = float(diff.mean())
        prev_roi = curr_roi

        window.append(score)
        avg_score = sum(window) / len(window)
        scores.append(avg_score)

        if avg_score < args.threshold:
            status = "STOPPED"
            color = (0, 0, 255)
            stopped_frames += 1
        else:
            status = "FARMING"
            color = (0, 255, 0)

        cv2.line(frame, (0, height // 2), (width, height // 2), color, 2)
        cv2.putText(frame, f"{status} | motion: {avg_score:.2f}", (30,60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        writer.write(frame)

    if scores:
        print(f"min: {min(scores)}")
        print(f"max: {max(scores)}")
        print(f"avg: {sum(scores) / len(scores)}")
        print(f"length: {len(scores)}")
        print(f"stopped_percent: {stopped_frames*100/len(scores):.2f}%")
finally:
    cap.release()
    if writer is not None:
        writer.release()
