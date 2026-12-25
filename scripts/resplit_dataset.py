from collections import defaultdict
import re
import shutil
from pathlib import Path
import numpy as np

SRC_DIR = Path("data/garden_cls_dataset")
DST_DIR = Path("data/garden_cls_clean")
CLUSTER_GAP = 90
SPLIT_GAP = 60
MAX_TRAIN_IN_LANE = 35

if DST_DIR.exists():
    shutil.rmtree(DST_DIR)

for split in ("train", "val"):
    for cls in ("in_lane", "lane_end"):
        (DST_DIR / split / cls).mkdir(parents=True, exist_ok=True)

in_lane_by_crop = defaultdict(list)
lane_end_by_crop = defaultdict(list)

for split in ("train", "val"):
    for cls in ("in_lane", "lane_end"):
        for path in (SRC_DIR / split / cls).iterdir():
            if not path.is_file():
                continue

            m = re.match(r"^(.+)_f(\d+)\.", path.name)
            if m is None:
                continue

            crop = m.group(1)
            frame_num = int(m.group(2))

            if cls == "in_lane":
                in_lane_by_crop[crop].append((frame_num, path))
            else:
                lane_end_by_crop[crop].append((frame_num, path))
for crop in sorted(in_lane_by_crop.keys()):
    in_items = sorted(in_lane_by_crop[crop])
    end_items = sorted(lane_end_by_crop[crop])

    clusters = []
    for frame_num, path in end_items:
        if not clusters:
            clusters.append([(frame_num, path)])
        else:
            last_frame_num, _ = clusters[-1][-1]
            if frame_num - last_frame_num > CLUSTER_GAP:
                clusters.append([(frame_num, path)])
            else:
                clusters[-1].append((frame_num, path))

    val_start = None
    if len(clusters) >= 5:
        val_start = clusters[-2][0][0]
    elif len(clusters) >= 2:
        before_last = sum(len(c) for c in clusters[:-1])
        if before_last >= 4:
            val_start = clusters[-1][0][0]
        else:
            val_start = None

    train_in = []
    val_in = []
    train_end = []
    val_end = []
    if val_start is None:
        train_in = in_items
        train_end = end_items
    else:
        train_in = [(f, p) for f, p in in_items if f <= val_start - SPLIT_GAP]
        val_in = [(f, p) for f, p in in_items if f >= val_start]
        train_end = [(f, p) for f, p in end_items if f <= val_start - SPLIT_GAP]
        val_end = [(f, p) for f, p in end_items if f >= val_start]

    if len(train_in) > MAX_TRAIN_IN_LANE:
        indices = np.linspace(0, len(train_in) - 1, MAX_TRAIN_IN_LANE, dtype=int)
        train_in = [train_in[i] for i in indices]

    for _, path in train_in:
        shutil.copy2(path, DST_DIR / "train" / "in_lane" / path.name)

    for _, path in val_in:
        shutil.copy2(path, DST_DIR / "val" / "in_lane" / path.name)

    for _, path in train_end:
        shutil.copy2(path, DST_DIR / "train" / "lane_end" / path.name)

    for _, path in val_end:
        shutil.copy2(path, DST_DIR / "val" / "lane_end" / path.name)

    print(f"train_in for {crop}: {len(train_in)}")
    print(f"val_in for {crop}: {len(val_in)}")
    print(f"train_end for {crop}: {len(train_end)}")
    print(f"val_end for {crop}: {len(val_end)-1}")
    print(" ")
