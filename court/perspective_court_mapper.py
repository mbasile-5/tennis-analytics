import argparse

import cv2
import numpy as np
from scipy.optimize import least_squares
from ultralytics import YOLO

from evaluate_court_model import (
    LANDMARKS,
    load_manual_points
)

from visibility_court_mapper import map_court

from automatic_court_mapper import (
    draw_mapping,
    manual_error
)

from detect_court_lines import detect_court_lines

from estimate_court_perspective import (
    group_lines,
    estimate_vanishing_point
)


MODEL_PATH = "runs/court_pose/first_model/weights/best.pt"


def correct_perspective(image, solution, predictions):

    H_original = solution["H"]

    # Detect actual court markings

    lines, _ = detect_court_lines(image)

    width_lines, length_lines = group_lines(
        lines,
        H_original,
        threshold=15
    )

    vp_width, width_inliers = (
        estimate_vanishing_point(width_lines)
    )

    vp_length, length_inliers = (
        estimate_vanishing_point(length_lines)
    )

    if vp_width is None or vp_length is None:

        return H_original, False

    # Use accepted neural-network landmarks
    # to determine court position and scale.

    names = solution["inliers"]

    court = np.array([
        LANDMARKS[name]
        for name in names
    ], dtype=float)

    pixels = np.array([
        predictions[name]["point"]
        for name in names
    ], dtype=float)

    height, width = image.shape[:2]

    scale = max(width, height)

    # Normalize image coordinates for
    # numerical stability.

    N = np.array([
        [1 / scale, 0, -width / (2 * scale)],
        [0, 1 / scale, -height / (2 * scale)],
        [0, 0, 1]
    ])

    vw = N @ vp_width
    vl = N @ vp_length

    vw /= np.linalg.norm(vw)
    vl /= np.linalg.norm(vl)

    # Center court coordinates around
    # the accepted landmark region.

    center = np.mean(court, axis=0)

    T = np.array([
        [1, 0, -center[0]],
        [0, 1, -center[1]],
        [0, 0, 1]
    ])

    centered = court - center

    normalized = (
        N @ np.column_stack([
            pixels,
            np.ones(len(pixels))
        ]).T
    ).T

    # Solve for the two directional scales
    # and two translation parameters.

    A = []
    b = []

    for (x, y), (u, v, _) in zip(
        centered,
        normalized
    ):

        A.append([
            x * (vw[0] - u * vw[2]),
            y * (vl[0] - u * vl[2]),
            1,
            0
        ])

        b.append(u)

        A.append([
            x * (vw[1] - v * vw[2]),
            y * (vl[1] - v * vl[2]),
            0,
            1
        ])

        b.append(v)

    A = np.array(A)
    b = np.array(b)

    if np.linalg.matrix_rank(A) < 4:

        return H_original, False

    params, _, _, _ = np.linalg.lstsq(
        A,
        b,
        rcond=None
    )

    def build_homography(params):

        a, b, tx, ty = params

        H_normalized = np.column_stack([
            a * vw,
            b * vl,
            np.array([tx, ty, 1.0])
        ])

        return np.linalg.inv(N) @ H_normalized @ T

    homogeneous = np.column_stack([
        court,
        np.ones(len(court))
    ])

    def residuals(params):

        H = build_homography(params)

        projected = (
            H @ homogeneous.T
        ).T

        depths = projected[:, 2]

        if np.any(depths <= 1e-6):

            return np.full(
                2 * len(court),
                10000.0
            )

        projected = (
            projected[:, :2]
            / depths[:, None]
        )

        return (projected - pixels).ravel()

    result = least_squares(
        residuals,
        params,
        loss="soft_l1",
        f_scale=10,
        max_nfev=100
    )

    H_corrected = build_homography(result.x)

    if not np.isfinite(H_corrected).all():

        return H_original, False

    if np.linalg.matrix_rank(H_corrected) < 3:

        return H_original, False

    projected = (
        H_corrected @ homogeneous.T
    ).T

    depths = projected[:, 2]

    if np.any(depths <= 1e-6):

        return H_original, False

    predicted_pixels = (
        projected[:, :2]
        / depths[:, None]
    )

    error = np.mean(
        np.linalg.norm(
            predicted_pixels - pixels,
            axis=1
        )
    )

    print(
        f"Perspective landmark error: "
        f"{error:.2f}px"
    )

    # Reject corrections that disagree
    # excessively with accepted landmarks.

    if error > 35:

        return H_original, False

    return H_corrected, True


def main(args):

    image = cv2.imread(args.image)

    if image is None:

        raise ValueError("Could not read image.")

    model = YOLO(args.model)

    solution, predictions = map_court(
        model,
        image
    )

    if solution is None:

        print("No initial mapping available.")
        return

    H_corrected, accepted = correct_perspective(
        image,
        solution,
        predictions
    )

    corrected = dict(solution)

    corrected["H"] = H_corrected

    corrected["source"] = (
        "Perspective corrected"
        if accepted
        else "Original - correction rejected"
    )

    corrected["optimization"] = None

    before = draw_mapping(
        image,
        solution,
        predictions
    )

    after = draw_mapping(
        image,
        corrected,
        predictions
    )

    # Compare against manual ground truth

    from pathlib import Path

    label_path = Path(
        "dataset/court_landmarks/labels"
    ) / (Path(args.image).stem + ".npz")

    print("\nPERSPECTIVE CORRECTION RESULTS")

    print(f"Correction accepted: {accepted}")

    if label_path.exists():

        manual = load_manual_points(label_path)

        original_error = manual_error(
            solution["H"],
            manual
        )

        corrected_error = manual_error(
            H_corrected,
            manual
        )

        if original_error is not None:
            print(f"Before: {original_error:.2f}px")

        if corrected_error is not None:
            print(f"After:  {corrected_error:.2f}px")

    comparison = np.hstack([
        before,
        after
    ])

    cv2.imwrite(
        "output-videos/perspective_comparison.jpg",
        comparison
    )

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

    cv2.imshow(
        "Original vs Perspective Corrected",
        display
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="dataset/court_pose/images/val/frame_0065.jpg"
    )

    parser.add_argument(
        "--model",
        default=MODEL_PATH
    )

    main(parser.parse_args())
