import argparse
import sys
from pathlib import Path

import cv2

parser = argparse.ArgumentParser()
parser.add_argument("--video", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--interval", type=float, default=0.5)
parser.add_argument("--prefix", type=str, default="")
args = parser.parse_args()

cap = cv2.VideoCapture(str(args.video))
if not cap.isOpened():
    print("Could not open video file")
    sys.exit(1)

try:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Width: {width}")
    print(f"Height: {height}")
    print(f"FPS: {fps}")
    print(f"Total Frames: {total_frames}")

    if fps <= 0:
        print("FPS is 0")
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.prefix}_" if args.prefix else ""
    step = max(1, round(fps * args.interval))

    frame_idx = 0
    saved_frames = 0
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_idx % step == 0:
            out_path = args.out / f"{prefix}frame_{saved_frames:05d}.jpg"
            cv2.imwrite(str(out_path), frame)

            if saved_frames == 0:
                print(f"Frame Shape: {frame.shape}")
                print(f"Frame Dtype: {frame.dtype}")

            saved_frames += 1

        frame_idx += 1

    print(f"Saved {saved_frames} frames into {args.out}")
finally:
    cap.release()