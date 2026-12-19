from ultralytics import YOLO
import cv2


MODEL_PATH = "runs/court_pose/first_model/weights/best.pt"

# Change this to an actual image that exists in your val folder
IMAGE_PATH = "dataset/court_pose/images/val/frame_0065.jpg"


model = YOLO(MODEL_PATH)

results = model(
    IMAGE_PATH,
    conf=0.25
)

result = results[0]

# Draw predicted box + keypoints
annotated = result.plot()

cv2.imshow(
    "Court Landmark Predictions",
    annotated
)

cv2.waitKey(0)
cv2.destroyAllWindows()
