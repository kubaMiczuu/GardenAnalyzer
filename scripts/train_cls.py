from torch.nn.functional import dropout
from ultralytics import YOLO

model = YOLO("yolo11s-cls.pt")

model.train(
    data="data/garden_cls_clean",
    epochs=50,
    patience=15,
    imgsz=320,
    batch=16,
    device=0,
    name="garden_v2",
    seed=42,
    erasing=0.1,
    dropout=0.15,
    fliplr=0.0
)
