# GardenAnalyzer

Passive Computer Vision video analyzer built to detect lane ends and stops in Minecraft singleplayer farming recordings (`.mp4`) purely from pixels — no game memory reading, no coordinates, no automation.

Combines classical Computer Vision (**OpenCV** frame-differencing motion analysis) with Deep Learning (**YOLO11-cls** fine-tuned on CUDA) using simple **sensor fusion** and temporal smoothing.

## How it works

1. **Motion signal (OpenCV):** compares consecutive grayscale frames (`cv2.absdiff`) with a rolling window to detect stops (`STOPPED` vs `FARMING`).
2. **Visual signal (YOLO11s-cls):** classifies each frame as `in_lane` or `lane_end` on GPU (~3 ms/frame on RTX 3050).
3. **Sensor fusion + HUD:** merges both signals into a unified alert status, overlays a live HUD on the output `.mp4`, and logs alert timestamps.

## Project structure

- `scripts/check_env.py` — verifies Python 3.12, PyTorch CUDA, OpenCV, Ultralytics, and CPU vs GPU benchmark.
- `scripts/extract_frames.py` — uniform frame sampler from `.mp4` videos.
- `scripts/adaptive_extract.py` — adaptive frame sampler with a pre-event ring buffer (`deque`) that samples densely around stops and sparsely mid-lane.
- `scripts/resplit_dataset.py` — cluster-aware temporal `train`/`val` splitter (prevents temporal data leakage and balances majority crops).
- `scripts/train_cls.py` — fine-tunes `YOLO11-cls` on GPU with early stopping.
- `scripts/motion_detector.py` — standalone OpenCV motion detector with HUD.
- `scripts/inspector.py` — full sensor-fusion video inspector (`YOLO` + `OpenCV` motion).

## Experiment summary

| Model | Backbone | Dataset | Best Epoch | `val_acc` | `val/loss` | Notes |
|---|---|---|---|---|---|---|
| `wheat_v1` | `yolo11n-cls` | 1 crop (wheat) | 28 | 100% | 0.006 | Generalized from rainy train to dry wheat & carrot |
| `garden_v1` | `yolo11n-cls` | 11 crops (clean split) | 5 | 84.7% | 0.496 | Early overfitting; FP on carrot & cocoa |
| `garden_v2` | `yolo11s-cls` | 11 crops (clean split) | 29 | **91.0%** | **0.397** | `dropout=0.15`, `erasing=0.1`, `fliplr=0.0`; 0 FP on val (`100%` precision) |

**Key takeaway from unseen test videos (13 crops):** `garden_v2` produced clean detections across all 11 trained crop layouts, while 2 held-out zero-shot crops (`pumpkin`, `brown_mushroom`) showed classic color-based domain shift (confusing orange/brown crops with brown end walls).

## Quick start

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run scripts/check_env.py

# Run sensor-fusion inspector on a video
uv run scripts/inspector.py \
  --video videos/wheat_test.mp4 \
  --weights runs/classify/garden_v2/weights/best.pt \
  --out runs/wheat_inspected.mp4
```
