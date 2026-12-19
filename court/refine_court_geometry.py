import cv2
import numpy as np

from evaluate_court_model import (
    LANDMARKS,
    COURT_LINES,
    calculate_homography,
    project_line,
)


def score_homography(H, predictions, threshold=25):

    names = list(predictions.keys())

    court_points = np.array(
        [LANDMARKS[name] for name in names],
        dtype=np.float32
    )

    image_points = np.array(
        [predictions[name]["point"] for name in names],
        dtype=np.float32
    )

    projected = cv2.perspectiveTransform(
        court_points.reshape(-1, 1, 2),
        H
    ).reshape(-1, 2)

    errors = np.linalg.norm(
        projected - image_points,
        axis=1
    )

    inliers = [
        name
        for name, error in zip(names, errors)
        if np.isfinite(error) and error <= threshold
    ]

    if len(inliers) < 4:
        return None

    # Check how much court area the inliers cover
    supported_points = np.array(
        [LANDMARKS[name] for name in inliers],
        dtype=np.float32
    )

    area = cv2.contourArea(
        cv2.convexHull(supported_points)
    )

    if area < 1.0:
        return None

    accepted_errors = errors[
        np.isfinite(errors) & (errors <= threshold)
    ]

    mean_error = float(np.mean(accepted_errors))

    # Reward:
    # - more consistent landmarks
    # - wider spatial distribution
    #
    # Penalize:
    # - large reprojection errors

    score = (
        len(inliers) * 10
        + min(area, 60) * 0.15
        - mean_error * 0.25
    )

    return {
        "score": score,
        "inliers": inliers,
        "error": mean_error,
        "area": area
    }


def select_best_homography(predictions, threshold=25):

    groups = {
        "all": predictions,

        "far": {
            name: value
            for name, value in predictions.items()
            if name.startswith("far_")
        },

        "near": {
            name: value
            for name, value in predictions.items()
            if name.startswith("near_")
        }
    }

    candidates = []

    for group_name, group in groups.items():

        points = {
            name: value["point"]
            for name, value in group.items()
        }

        H, initial_inliers = calculate_homography(
            points,
            threshold
        )

        if H is None:
            continue

        evaluation = score_homography(
            H,
            predictions,
            threshold
        )

        if evaluation is None:
            continue

        candidates.append({
            "H": H,
            "group": group_name,
            **evaluation
        })

    if not candidates:
        return None

    best = max(
        candidates,
        key=lambda candidate: candidate["score"]
    )

    return best


def draw_refined_court(image, solution):

    output = image.copy()

    if solution is None:
        return output

    H = solution["H"]
    inliers = solution["inliers"]

    height, width = image.shape[:2]

    # Draw the regulation court using the
    # selected homography.

    reference = np.mean(
        [LANDMARKS[name] for name in inliers],
        axis=0
    )

    for start, end in COURT_LINES:

        projected = project_line(
            start,
            end,
            H,
            reference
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
                (0, 255, 0),
                3,
                cv2.LINE_AA
            )

    return output
