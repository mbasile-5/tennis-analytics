from ultralytics import YOLO
import cv2
import numpy as np


# --------------------------------------------------
# Paths
# --------------------------------------------------

MODEL_PATH = "runs/court_pose/first_model/weights/best.pt"

# Change this to whichever image you want to test
IMAGE_PATH = "dataset/court_pose/images/val/frame_0065.jpg"


# --------------------------------------------------
# Regulation tennis court dimensions
# meters
# --------------------------------------------------

COURT_WIDTH = 10.97
COURT_LENGTH = 23.77

SINGLES_WIDTH = 8.23

SINGLES_LEFT = (
    COURT_WIDTH - SINGLES_WIDTH
) / 2.0

SINGLES_RIGHT = (
    COURT_WIDTH + SINGLES_WIDTH
) / 2.0

CENTER_X = COURT_WIDTH / 2.0

NET_Y = COURT_LENGTH / 2.0

FAR_SERVICE_Y = NET_Y - 6.40
NEAR_SERVICE_Y = NET_Y + 6.40


# --------------------------------------------------
# IMPORTANT:
# Must be in EXACT same order as training.
# --------------------------------------------------

KEYPOINT_NAMES = [
    "far_left_doubles_baseline",
    "far_left_singles_baseline",
    "far_center_baseline",
    "far_right_singles_baseline",
    "far_right_doubles_baseline",

    "far_left_singles_service",
    "far_center_service",
    "far_right_singles_service",

    "near_left_singles_service",
    "near_center_service",
    "near_right_singles_service",

    "near_left_doubles_baseline",
    "near_left_singles_baseline",
    "near_center_baseline",
    "near_right_singles_baseline",
    "near_right_doubles_baseline",
]


# --------------------------------------------------
# Real-world coordinate for each keypoint.
#
# SAME order as KEYPOINT_NAMES.
# --------------------------------------------------

COURT_KEYPOINTS = np.array([
    # Far baseline
    [0.0, 0.0],
    [SINGLES_LEFT, 0.0],
    [CENTER_X, 0.0],
    [SINGLES_RIGHT, 0.0],
    [COURT_WIDTH, 0.0],

    # Far service line
    [SINGLES_LEFT, FAR_SERVICE_Y],
    [CENTER_X, FAR_SERVICE_Y],
    [SINGLES_RIGHT, FAR_SERVICE_Y],

    # Near service line
    [SINGLES_LEFT, NEAR_SERVICE_Y],
    [CENTER_X, NEAR_SERVICE_Y],
    [SINGLES_RIGHT, NEAR_SERVICE_Y],

    # Near baseline
    [0.0, COURT_LENGTH],
    [SINGLES_LEFT, COURT_LENGTH],
    [CENTER_X, COURT_LENGTH],
    [SINGLES_RIGHT, COURT_LENGTH],
    [COURT_WIDTH, COURT_LENGTH],

], dtype=np.float32)


# --------------------------------------------------
# Lines we want to draw on the court
# --------------------------------------------------

COURT_LINES = [

    # Doubles sidelines
    ((0.0, 0.0), (0.0, COURT_LENGTH)),
    ((COURT_WIDTH, 0.0),
     (COURT_WIDTH, COURT_LENGTH)),

    # Singles sidelines
    ((SINGLES_LEFT, 0.0),
     (SINGLES_LEFT, COURT_LENGTH)),

    ((SINGLES_RIGHT, 0.0),
     (SINGLES_RIGHT, COURT_LENGTH)),

    # Baselines
    ((0.0, 0.0),
     (COURT_WIDTH, 0.0)),

    ((0.0, COURT_LENGTH),
     (COURT_WIDTH, COURT_LENGTH)),

    # Service lines
    ((SINGLES_LEFT, FAR_SERVICE_Y),
     (SINGLES_RIGHT, FAR_SERVICE_Y)),

    ((SINGLES_LEFT, NEAR_SERVICE_Y),
     (SINGLES_RIGHT, NEAR_SERVICE_Y)),

    # Center service lines
    ((CENTER_X, FAR_SERVICE_Y),
     (CENTER_X, NET_Y)),

    ((CENTER_X, NET_Y),
     (CENTER_X, NEAR_SERVICE_Y)),

    # Net
    ((0.0, NET_Y),
     (COURT_WIDTH, NET_Y)),
]


# --------------------------------------------------
# Project a real court coordinate onto image
# --------------------------------------------------

def project_point(court_point, H_court_to_image):

    point = np.array(
        [[[
            court_point[0],
            court_point[1]
        ]]],
        dtype=np.float32
    )

    projected = cv2.perspectiveTransform(
        point,
        H_court_to_image
    )[0][0]

    return (
        int(round(projected[0])),
        int(round(projected[1]))
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

model = YOLO(MODEL_PATH)

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise ValueError(
        f"Could not read image: {IMAGE_PATH}"
    )


results = model(
    image,
    conf=0.20,
    verbose=False
)

result = results[0]


# --------------------------------------------------
# Make sure court was detected
# --------------------------------------------------

if result.keypoints is None:
    raise ValueError(
        "No court keypoints detected."
    )

if len(result.keypoints) == 0:
    raise ValueError(
        "No court detected."
    )


# Use first detected court
keypoints = result.keypoints.xy[0].cpu().numpy()


# --------------------------------------------------
# Keypoint confidence
# --------------------------------------------------

if result.keypoints.conf is not None:
    confidences = (
        result.keypoints.conf[0]
        .cpu()
        .numpy()
    )
else:
    confidences = np.ones(
        len(keypoints)
    )


# --------------------------------------------------
# Only use reliable predicted landmarks
# --------------------------------------------------

KEYPOINT_CONFIDENCE = 0.25

image_points = []
court_points = []

print()
print("Predicted landmarks:")
print()


for i, (
    image_point,
    confidence
) in enumerate(
    zip(
        keypoints,
        confidences
    )
):

    x = float(image_point[0])
    y = float(image_point[1])

    if confidence < KEYPOINT_CONFIDENCE:
        continue

    # Some pose models represent missing
    # keypoints around (0,0).
    if x <= 1 or y <= 1:
        continue

    image_points.append(
        [x, y]
    )

    court_points.append(
        COURT_KEYPOINTS[i]
    )

    print(
        f"{KEYPOINT_NAMES[i]}: "
        f"({x:.1f}, {y:.1f}) "
        f"conf={confidence:.2f}"
    )


image_points = np.array(
    image_points,
    dtype=np.float32
)

court_points = np.array(
    court_points,
    dtype=np.float32
)


print()
print(
    f"Using {len(image_points)} "
    f"landmarks for homography."
)


# --------------------------------------------------
# Need at least four points
# --------------------------------------------------

if len(image_points) < 4:

    raise ValueError(
        "Not enough confident court landmarks "
        "to calculate homography."
    )


# --------------------------------------------------
# IMAGE -> COURT
# --------------------------------------------------

H_image_to_court, mask = (
    cv2.findHomography(
        image_points,
        court_points,
        cv2.RANSAC,
        5.0
    )
)


if H_image_to_court is None:

    raise ValueError(
        "Could not calculate homography."
    )


# --------------------------------------------------
# We need COURT -> IMAGE to draw court
# --------------------------------------------------

H_court_to_image = np.linalg.inv(
    H_image_to_court
)


# --------------------------------------------------
# Draw predicted keypoints
# --------------------------------------------------

output = image.copy()


for i, (
    image_point,
    confidence
) in enumerate(
    zip(
        keypoints,
        confidences
    )
):

    if confidence < KEYPOINT_CONFIDENCE:
        continue

    x = int(
        round(image_point[0])
    )

    y = int(
        round(image_point[1])
    )

    cv2.circle(
        output,
        (x, y),
        7,
        (0, 0, 255),
        -1
    )


# --------------------------------------------------
# Draw regulation court
# --------------------------------------------------

for start, end in COURT_LINES:

    p1 = project_point(
        start,
        H_court_to_image
    )

    p2 = project_point(
        end,
        H_court_to_image
    )

    cv2.line(
        output,
        p1,
        p2,
        (0, 255, 0),
        3,
        cv2.LINE_AA
    )


# --------------------------------------------------
# Display
# --------------------------------------------------

cv2.putText(
    output,
    (
        f"Automatic Court Mapping - "
        f"{len(image_points)} landmarks"
    ),
    (25, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2,
    cv2.LINE_AA
)


cv2.imshow(
    "Automatic Court Overlay",
    output
)


cv2.waitKey(0)
cv2.destroyAllWindows()
