from ultralytics import YOLO


model = YOLO(
    "yolo26n-pose.pt"
)


model.train(
    data="dataset/court_pose/court_pose.yaml",

    epochs=100,

    imgsz=640,

    batch=4,

    # IMPORTANT:
    # Don't horizontally flip the court because
    # our left/right landmark identities are fixed.
    fliplr=0.0,

    project="runs/court_pose",

    name="first_model"
)
