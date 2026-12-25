import argparse
import sys
from collections import deque
from pathlib import Path
import numpy as np

import cv2

parser = argparse.ArgumentParser()
parser.add_argument("--video", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--prefix", type=str, default=None)
parser.add_argument("--threshold", type=float, default=3.5)
parser.add_argument("--in-lane-interval", type=float, default=4.0)
parser.add_argument("--end-interval", type=float, default=0.2)
parser.add_argument("--pre-seconds", type=float, default=1.0)
parser.add_argument("--post-seconds", type=float, default=1.0)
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

    if fps <= 0:
        print("FPS is 0")
        sys.exit(1)

    in_lane_dir = args.out / "candidates_in_lane"
    end_dir = args.out / "candidates_lane_end"
    in_lane_dir.mkdir(parents=True, exist_ok=True)
    end_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{args.prefix}_" if args.prefix else ""

    in_lane_step = max(1, round(fps * args.in_lane_interval))
    end_step = max(1, round(fps * args.end_interval))
    pre_frames = max(1, round(fps * args.pre_seconds))
    post_frames = max(1, round(fps * args.post_seconds))

    prev_small = None
    motion_window = deque(maxlen=8)
    scores = []

    pre_buffer = deque(maxlen=pre_frames)
    saved_end_indices = set()
    prev_stopped = False
    post_frames_left = 0
    frame_idx = 0
    saved_in_lane = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        curr_small = cv2.resize(gray, (320, 180))

        if prev_small is None:
            prev_small = curr_small
            frame_idx+=1
            continue

        diff = cv2.absdiff(curr_small, prev_small)
        prev_small = curr_small
        score = float(diff.mean())
        motion_window.append(score)
        avg_score = sum(motion_window) / len(motion_window)
        is_stopped = avg_score < args.threshold
        scores.append(avg_score)

        pre_buffer.append((frame_idx, frame))

        if is_stopped and not prev_stopped:
            for buf_idx, buf_frame in list(pre_buffer)[::end_step]:
                if buf_idx not in saved_end_indices:
                    out_path = end_dir/ f"{prefix}f{buf_idx:06d}.jpg"
                    cv2.imwrite(str(out_path), buf_frame)
                    saved_end_indices.add(buf_idx)

            post_frames_left = post_frames

        if post_frames_left > 0:
            if frame_idx % end_step == 0 and frame_idx not in saved_end_indices:
                out_path = end_dir / f"{prefix}f{frame_idx:06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved_end_indices.add(frame_idx)

            post_frames_left -= 1

        elif not is_stopped:
            if frame_idx % in_lane_step == 0:
                out_path = in_lane_dir / f"{prefix}f{frame_idx:06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved_in_lane += 1

        prev_stopped = is_stopped
        frame_idx += 1

    if scores:
        print(f"min: {min(scores)}")
        print(f"max: {max(scores)}")
        print(f"avg: {sum(scores) / len(scores)}")
        print(np.percentile(scores, [5, 10, 25, 50]))

    print(f"candidates in lane: {saved_in_lane}")
    print(f"candidates lane end: {len(saved_end_indices)}")

finally:
    cap.release()