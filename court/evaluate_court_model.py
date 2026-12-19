import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


MODEL_PATH = "runs/court_pose/first_model/weights/best.pt"

LABELS_DIR = Path("dataset/court_landmarks/labels")
VAL_DIR = Path("dataset/court_pose/images/val")


# --------------------------------------------------
# Regulation court dimensions (meters)
# --------------------------------------------------

WIDTH = 10.97
LENGTH = 23.77

LEFT = 1.37
RIGHT = 9.60

CENTER = WIDTH / 2
NET = LENGTH / 2

FAR_SERVICE = NET - 6.40
NEAR_SERVICE = NET + 6.40


# IMPORTANT: Same order as the training dataset

LANDMARKS = {
    "far_left_doubles_baseline": (0, 0),
    "far_left_singles_baseline": (LEFT, 0),
    "far_center_baseline": (CENTER, 0),
    "far_right_singles_baseline": (RIGHT, 0),
    "far_right_doubles_baseline": (WIDTH, 0),

    "far_left_singles_service": (LEFT, FAR_SERVICE),
    "far_center_service": (CENTER, FAR_SERVICE),
    "far_right_singles_service": (RIGHT, FAR_SERVICE),

    "near_left_singles_service": (LEFT, NEAR_SERVICE),
    "near_center_service": (CENTER, NEAR_SERVICE),
    "near_right_singles_service": (RIGHT, NEAR_SERVICE),

    "near_left_doubles_baseline": (0, LENGTH),
    "near_left_singles_baseline": (LEFT, LENGTH),
    "near_center_baseline": (CENTER, LENGTH),
    "near_right_singles_baseline": (RIGHT, LENGTH),
    "near_right_doubles_baseline": (WIDTH, LENGTH),
}

KEYPOINT_NAMES = list(LANDMARKS.keys())


# --------------------------------------------------
# Regulation court lines
# --------------------------------------------------

# --------------------------------------------------
# Regulation court lines, divided into smaller segments
# --------------------------------------------------

COURT_LINES = []

# Important positions along the length of the court
Y_POSITIONS = [
    0.0,
    FAR_SERVICE,
    NET,
    NEAR_SERVICE,
    LENGTH
]

# Doubles and singles sidelines
for x in [0.0, LEFT, RIGHT, WIDTH]:

    for i in range(len(Y_POSITIONS) - 1):

        COURT_LINES.append((
            (x, Y_POSITIONS[i]),
            (x, Y_POSITIONS[i + 1])
        ))


# Far and near baselines
COURT_LINES.extend([
    ((0, 0), (WIDTH, 0)),
    ((0, LENGTH), (WIDTH, LENGTH))
])


# Service lines
COURT_LINES.extend([
    ((LEFT, FAR_SERVICE), (RIGHT, FAR_SERVICE)),
    ((LEFT, NEAR_SERVICE), (RIGHT, NEAR_SERVICE))
])


# Center service lines
COURT_LINES.extend([
    ((CENTER, FAR_SERVICE), (CENTER, NET)),
    ((CENTER, NET), (CENTER, NEAR_SERVICE))
])


# Net position at ground level
COURT_LINES.append(
    ((0, NET), (WIDTH, NET))
)

def subdivide_lines(lines, max_length=1.0):

    segments = []

    for start, end in lines:

        start = np.array(start, dtype=float)
        end = np.array(end, dtype=float)

        length = np.linalg.norm(end - start)

        count = max(
            1,
            int(np.ceil(length / max_length))
        )

        for i in range(count):

            t1 = i / count
            t2 = (i + 1) / count

            p1 = start + t1 * (end - start)
            p2 = start + t2 * (end - start)

            segments.append((
                tuple(p1),
                tuple(p2)
            ))

    return segments


COURT_LINES = subdivide_lines(
    COURT_LINES,
    max_length=1.0
)

# --------------------------------------------------
# Load manually labeled landmarks
# --------------------------------------------------

def load_manual_points(label_path):

    with np.load(label_path) as data:

        names = data["landmark_names"]
        points = data["image_points"]

        return {
            str(name): np.array(point, dtype=float)
            for name, point in zip(names, points)
        }


# --------------------------------------------------
# Get landmarks from trained model
# --------------------------------------------------

def predict_landmarks(model, image, threshold):

    result = model(
        image,
        conf=0.10,
        verbose=False
    )[0]

    if result.keypoints is None:
        return {}

    if len(result.keypoints) == 0:
        return {}

    index = int(result.boxes.conf.argmax().item())

    raw = result.keypoints.data[index].cpu().numpy()

    if len(raw) != len(KEYPOINT_NAMES):
        raise ValueError("Unexpected number of keypoints.")

    if raw.shape[1] < 3:
        raise ValueError("Missing keypoint confidences.")

    predictions = {}

    height, width = image.shape[:2]

    for name, point in zip(KEYPOINT_NAMES, raw):

        x, y, confidence = point

        if confidence < threshold:
            continue

        if not np.isfinite(point).all():
            continue

        if not (0 <= x < width and 0 <= y < height):
            continue

        predictions[name] = {
            "point": np.array([x, y]),
            "confidence": float(confidence)
        }

    return predictions


# --------------------------------------------------
# Compare predictions against manual labels
# --------------------------------------------------

def evaluate_predictions(manual, predicted):

    errors = []

    print("\nLANDMARK EVALUATION")
    print("-" * 75)

    for name, actual in manual.items():

        if name not in predicted:

            print(f"{name:32s} MISSING")
            continue

        prediction = predicted[name]["point"]
        confidence = predicted[name]["confidence"]

        error = np.linalg.norm(
            prediction - actual
        )

        errors.append(error)

        print(
            f"{name:32s} "
            f"error={error:7.2f}px "
            f"conf={confidence:.2f}"
        )

    print("-" * 75)

    print(f"Manually labeled points: {len(manual)}")
    print(f"Predicted points: {len(predicted)}")
    print(f"Matching landmarks: {len(errors)}")

    if errors:

        print(
            f"Mean pixel error: "
            f"{np.mean(errors):.2f}px"
        )

        print(
            f"Median pixel error: "
            f"{np.median(errors):.2f}px"
        )

        print(
            f"Maximum pixel error: "
            f"{np.max(errors):.2f}px"
        )

    print()


# --------------------------------------------------
# Calculate court -> image homography
# --------------------------------------------------

def calculate_homography(points, threshold):

    names = [
        name for name in points
        if name in LANDMARKS
    ]

    if len(names) < 4:
        return None, []

    court_points = np.array(
        [LANDMARKS[name] for name in names],
        dtype=np.float32
    )

    image_points = np.array(
        [points[name] for name in names],
        dtype=np.float32
    )

    # Reject nearly degenerate point arrangements

    if cv2.contourArea(
        cv2.convexHull(court_points)
    ) < 1.0:
        return None, []

    if cv2.contourArea(
        cv2.convexHull(image_points)
    ) < 100:
        return None, []

    # IMPORTANT:
    # Destination is image pixels.
    # Therefore the RANSAC threshold is in pixels.

    H, mask = cv2.findHomography(
        court_points,
        image_points,
        cv2.RANSAC,
        threshold
    )

    if H is None or mask is None:
        return None, []

    if not np.isfinite(H).all():
        return None, []

    inliers = [
        name
        for name, keep in zip(names, mask.ravel())
        if keep
    ]

    if len(inliers) < 4:
        return None, []

    supported_court = np.array(
        [LANDMARKS[name] for name in inliers],
        dtype=np.float32
    )

    if cv2.contourArea(
        cv2.convexHull(supported_court)
    ) < 1.0:
        return None, []

    return H, inliers


# --------------------------------------------------
# Safely project a court line
# --------------------------------------------------

def project_line(start, end, H, reference):

    points = np.array([
        [start[0], start[1], 1.0],
        [end[0], end[1], 1.0]
    ])

    projected = (H @ points.T).T

    reference_depth = (
        H @ np.array([reference[0], reference[1], 1])
    )[2]

    depths = projected[:, 2]

    # Avoid projecting through the vanishing horizon.

    if abs(reference_depth) < 1e-9:
        return None

    if np.any(abs(depths) < 1e-9):
        return None

    if np.any(depths * reference_depth <= 0):
        return None

    pixels = projected[:, :2] / depths[:, None]

    if not np.isfinite(pixels).all():
        return None

    if np.max(np.abs(pixels)) > 1e7:
        return None

    return [
        tuple(np.round(point).astype(int))
        for point in pixels
    ]


# --------------------------------------------------
# Draw reconstructed court
# --------------------------------------------------

def draw_court(image, H, inliers, color):

    output = image.copy()

    if H is None:
        return output

    height, width = output.shape[:2]

    reference = np.mean(
        [LANDMARKS[name] for name in inliers],
        axis=0
    )

    for start, end in COURT_LINES:

        projected = project_line(
            start, end, H, reference
        )

        if projected is None:
            continue

        p1, p2 = projected

        visible, p1, p2 = cv2.clipLine(
            (0, 0, width, height),
            p1,
            p2
        )

        if visible:

            cv2.line(
                output,
                p1,
                p2,
                color,
                3,
                cv2.LINE_AA
            )

    return output


# --------------------------------------------------
# Draw landmark points
# --------------------------------------------------

def draw_points(image, points, color):

    for name, point in points.items():

        x, y = np.round(point).astype(int)

        cv2.circle(
            image,
            (x, y),
            7,
            color,
            -1
        )

        index = KEYPOINT_NAMES.index(name)

        cv2.putText(
            image,
            str(index),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )


def add_title(image, title):

    cv2.rectangle(
        image,
        (0, 0),
        (image.shape[1], 65),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        image,
        title,
        (20, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main(args):

    if args.image:

        image_path = Path(args.image)

    else:

        images = sorted(
            p for p in VAL_DIR.glob("*")
            if p.suffix.lower() in [
                ".jpg", ".jpeg", ".png"
            ]
            and (LABELS_DIR / (p.stem + ".npz")).exists()
        )

        if not images:
            raise ValueError("No validation images with labels found.")

        image_path = images[0]

    label_path = LABELS_DIR / (
        image_path.stem + ".npz"
    )

    print(f"Testing image: {image_path}")
    print(f"Manual labels: {label_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Could not read image.")

    manual = load_manual_points(label_path)

    model = YOLO(args.model)

    predicted = predict_landmarks(
        model,
        image,
        args.confidence
    )

    evaluate_predictions(manual, predicted)

    predicted_points = {
        name: value["point"]
        for name, value in predicted.items()
    }

    # Fit two independent homographies

    H_manual, manual_inliers = calculate_homography(
        manual,
        args.ransac
    )

    H_predicted, predicted_inliers = calculate_homography(
        predicted_points,
        args.ransac
    )

    print(
        f"Manual homography: "
        f"{len(manual_inliers)}/{len(manual)} inliers"
    )

    print(
        f"Automatic homography: "
        f"{len(predicted_inliers)}/"
        f"{len(predicted_points)} inliers"
    )

    print("\nAccepted automatic landmarks:")

    for name in predicted_inliers:
        print(f"  {name}")

    print("\nRejected automatic landmarks:")

    for name in predicted_points:

        if name not in predicted_inliers:
            print(f"  {name}")

    # Compare reconstructed court against manual labels

    if H_predicted is not None:

        names = list(manual.keys())

        known_points = np.array(
            [LANDMARKS[name] for name in names],
            dtype=np.float32
        )

        projected = cv2.perspectiveTransform(
            known_points.reshape(-1, 1, 2),
            H_predicted
        ).reshape(-1, 2)

        actual = np.array(
            [manual[name] for name in names]
        )

        errors = np.linalg.norm(
            projected - actual,
            axis=1
        )

        print(
            f"\nAutomatic court reconstruction error: "
            f"{np.mean(errors):.2f}px"
        )

    # ----------------------------------------------
    # Left image: manually calibrated court
    # ----------------------------------------------

    manual_image = draw_court(
        image,
        H_manual,
        manual_inliers,
        (0, 255, 0)
    )

    draw_points(
        manual_image,
        manual,
        (0, 255, 255)
    )

    add_title(
        manual_image,
        "Manual ground truth"
        if H_manual is not None
        else "Manual homography unavailable"
    )

    # ----------------------------------------------
    # Right image: automatically reconstructed court
    # ----------------------------------------------

    auto_image = draw_court(
        image,
        H_predicted,
        predicted_inliers,
        (0, 255, 0)
    )

    accepted = {
        name: predicted_points[name]
        for name in predicted_inliers
    }

    rejected = {
        name: point
        for name, point in predicted_points.items()
        if name not in predicted_inliers
    }

    draw_points(
        auto_image,
        accepted,
        (0, 255, 255)
    )

    draw_points(
        auto_image,
        rejected,
        (0, 0, 255)
    )

    add_title(
        auto_image,
        "Automatic reconstruction"
        if H_predicted is not None
        else "Automatic homography unavailable"
    )

    # ----------------------------------------------
    # Side-by-side comparison
    # ----------------------------------------------

    comparison = np.hstack([
        manual_image,
        auto_image
    ])

    scale = min(
        1.0,
        1600 / comparison.shape[1]
    )

    display = cv2.resize(
        comparison,
        None,
        fx=scale,
        fy=scale
    )

    output_path = Path(
        "output-videos/court_evaluation.jpg"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(output_path),
        comparison
    )

    print(f"\nSaved comparison: {output_path}")

    cv2.imshow(
        "Court Model Evaluation",
        display
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=MODEL_PATH
    )

    parser.add_argument(
        "--image",
        default=None
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.40
    )

    parser.add_argument(
        "--ransac",
        type=float,
        default=12.0
    )

    main(parser.parse_args())
