from ultralytics import YOLO
import cv2
import numpy as np


MODEL_PATH = "runs/court_pose/first_model/weights/best.pt"

IMAGE_PATH = "dataset/court_pose/images/val/frame_0065.jpg"


COURT_WIDTH = 10.97
COURT_LENGTH = 23.77
SINGLES_WIDTH = 8.23

SINGLES_LEFT = (COURT_WIDTH - SINGLES_WIDTH) / 2.0
SINGLES_RIGHT = COURT_WIDTH - SINGLES_LEFT

CENTER_X = COURT_WIDTH / 2.0
NET_Y = COURT_LENGTH / 2.0

FAR_SERVICE_Y = NET_Y - 6.40
NEAR_SERVICE_Y = NET_Y + 6.40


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


COURT_KEYPOINTS = np.array([
    [0.0, 0.0],
    [SINGLES_LEFT, 0.0],
    [CENTER_X, 0.0],
    [SINGLES_RIGHT, 0.0],
    [COURT_WIDTH, 0.0],

    [SINGLES_LEFT, FAR_SERVICE_Y],
    [CENTER_X, FAR_SERVICE_Y],
    [SINGLES_RIGHT, FAR_SERVICE_Y],

    [SINGLES_LEFT, NEAR_SERVICE_Y],
    [CENTER_X, NEAR_SERVICE_Y],
    [SINGLES_RIGHT, NEAR_SERVICE_Y],

    [0.0, COURT_LENGTH],
    [SINGLES_LEFT, COURT_LENGTH],
    [CENTER_X, COURT_LENGTH],
    [SINGLES_RIGHT, COURT_LENGTH],
    [COURT_WIDTH, COURT_LENGTH],
], dtype=np.float32)


COURT_LINES = [
    # Doubles sidelines
    ((0.0, 0.0), (0.0, COURT_LENGTH)),
    ((COURT_WIDTH, 0.0), (COURT_WIDTH, COURT_LENGTH)),

    # Singles sidelines
    ((SINGLES_LEFT, 0.0), (SINGLES_LEFT, COURT_LENGTH)),
    ((SINGLES_RIGHT, 0.0), (SINGLES_RIGHT, COURT_LENGTH)),

    # Baselines
    ((0.0, 0.0), (COURT_WIDTH, 0.0)),
    ((0.0, COURT_LENGTH), (COURT_WIDTH, COURT_LENGTH)),

    # Service lines
    (
        (SINGLES_LEFT, FAR_SERVICE_Y),
        (SINGLES_RIGHT, FAR_SERVICE_Y)
    ),
    (
        (SINGLES_LEFT, NEAR_SERVICE_Y),
        (SINGLES_RIGHT, NEAR_SERVICE_Y)
    ),

    # Center service lines
    (
        (CENTER_X, FAR_SERVICE_Y),
        (CENTER_X, NET_Y)
    ),
    (
        (CENTER_X, NET_Y),
        (CENTER_X, NEAR_SERVICE_Y)
    ),

    # Net
    ((0.0, NET_Y), (COURT_WIDTH, NET_Y))
]


KEYPOINT_CONFIDENCE = 0.25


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

    return projected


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


if result.keypoints is None:
    raise ValueError(
        "No court keypoints detected."
    )

if len(result.keypoints) == 0:
    raise ValueError(
        "No court detected."
    )


keypoints = (
    result.keypoints.xy[0]
    .cpu()
    .numpy()
)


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


output = image.copy()

image_points = []
court_points = []
visible_points = []


print()
print("Confident predicted landmarks:")
print()


for i, (point, confidence) in enumerate(
    zip(keypoints, confidences)
):

    if confidence < KEYPOINT_CONFIDENCE:
        continue

    x = float(point[0])
    y = float(point[1])

    if x <= 1 or y <= 1:
        continue

    image_points.append(
        [x, y]
    )

    court_points.append(
        COURT_KEYPOINTS[i]
    )

    visible_points.append(
        [x, y]
    )

    print(
        f"{KEYPOINT_NAMES[i]}: "
        f"({x:.1f}, {y:.1f}) "
        f"conf={confidence:.2f}"
    )

    x_int = int(round(x))
    y_int = int(round(y))

    # Predicted keypoint
    cv2.circle(
        output,
        (x_int, y_int),
        7,
        (0, 0, 255),
        -1
    )

    short_name = (
        KEYPOINT_NAMES[i]
        .replace("singles_", "")
        .replace("doubles_", "")
    )

    cv2.putText(
        output,
        short_name,
        (x_int + 8, y_int - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255),
        1,
        cv2.LINE_AA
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


if len(image_points) < 4:
    raise ValueError(
        "Need at least 4 confident landmarks."
    )


# --------------------------------------------------
# IMAGE -> COURT homography
# --------------------------------------------------

H_image_to_court, mask = cv2.findHomography(
    image_points,
    court_points,
    cv2.RANSAC,
    5.0
)

if H_image_to_court is None:
    raise ValueError(
        "Could not calculate homography."
    )


# --------------------------------------------------
# COURT -> IMAGE for drawing
# --------------------------------------------------

H_court_to_image = np.linalg.inv(
    H_image_to_court
)


# --------------------------------------------------
# Draw supported local region
# --------------------------------------------------

if len(visible_points) >= 3:

    visible_array = np.array(
        visible_points,
        dtype=np.float32
    )

    hull = cv2.convexHull(
        visible_array
    )

    hull_int = np.round(
        hull
    ).astype(np.int32)

    overlay = output.copy()

    cv2.fillPoly(
        overlay,
        [hull_int],
        (0, 255, 0)
    )

    output = cv2.addWeighted(
        overlay,
        0.12,
        output,
        0.88,
        0
    )

    # Strong solid border = directly supported region
    cv2.polylines(
        output,
        [hull_int],
        True,
        (0, 255, 0),
        4,
        cv2.LINE_AA
    )


# --------------------------------------------------
# Draw extrapolated full court
# --------------------------------------------------

height, width = output.shape[:2]

for start, end in COURT_LINES:

    p1 = project_point(
        start,
        H_court_to_image
    )

    p2 = project_point(
        end,
        H_court_to_image
    )

    if not (
        np.isfinite(p1).all()
        and np.isfinite(p2).all()
    ):
        continue

    p1_int = (
        int(round(p1[0])),
        int(round(p1[1]))
    )

    p2_int = (
        int(round(p2[0])),
        int(round(p2[1]))
    )

    # Thin line = extrapolated court geometry
    cv2.line(
        output,
        p1_int,
        p2_int,
        (0, 180, 0),
        2,
        cv2.LINE_AA
    )


# --------------------------------------------------
# Status label
# --------------------------------------------------

cv2.rectangle(
    output,
    (15, 15),
    (800, 100),
    (0, 0, 0),
    -1
)

cv2.putText(
    output,
    (
        f"Automatic court mapping - "
        f"{len(image_points)} landmarks"
    ),
    (30, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.75,
    (255, 255, 255),
    2,
    cv2.LINE_AA
)

cv2.putText(
    output,
    "Thick outline = supported region | Thin lines = extrapolated court",
    (30, 82),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.55,
    (255, 255, 255),
    1,
    cv2.LINE_AA
)


cv2.imshow(
    "Automatic Court Mapping",
    output
)

cv2.waitKey(0)
cv2.destroyAllWindows()
