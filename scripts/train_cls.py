from ultralytics import YOLO

model = YOLO("yolo11n-cls.pt")

model.train(
    data="data/wheat_cls_dataset",
    epochs=30,
    imgsz=320,
    batch=16,
    device=0,
    project="runs/classify",
    name="wheat_v1",
    seed=42
)
