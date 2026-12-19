import argparse
from pathlib import Path

import cv2
import numpy as np

from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from ultralytics import YOLO

from evaluate_court_model import (
    LANDMARKS,
    COURT_LINES,
    NET,
    predict_landmarks,
    load_manual_points
)

from refine_court_geometry import (
    select_best_homography,
    draw_refined_court
)

from refine_white_lines import (
    white_line_mask
)


# --------------------------------------------------
# Sample real-world points along every court line
# --------------------------------------------------

def sample_court_lines(spacing=0.15):

    points = []

    for start, end in COURT_LINES:

        start = np.array(start, dtype=float)
        end = np.array(end, dtype=float)

        # There isn't a painted white line directly
        # underneath the net. Don't optimize against it.

        if (
            np.isclose(start[1], NET)
            and np.isclose(end[1], NET)
        ):
            continue

        length = np.linalg.norm(end - start)

        count = max(
            2,
            int(np.ceil(length / spacing)) + 1
        )

        for t in np.linspace(0, 1, count):

            point = start + t * (end - start)

            points.append(point)

    return np.unique(
        np.round(points, 5),
        axis=0
    )


# --------------------------------------------------
# Distance to nearest white marking
# --------------------------------------------------

def create_distance_map(image):

    mask = white_line_mask(image)

    inverted = cv2.bitwise_not(mask)

    distances = cv2.distanceTransform(
        inverted,
        cv2.DIST_L2,
        5
    )

    return mask, distances


# --------------------------------------------------
# Project court points into the image
# --------------------------------------------------

def project_points(points, H):

    homogeneous = np.column_stack([
        points,
        np.ones(len(points))
    ])

    projected = (H @ homogeneous.T).T

    depth = projected[:, 2]

    safe_depth = np.where(
        np.abs(depth) < 1e-9,
        1e-9,
        depth
    )

    pixels = (
        projected[:, :2]
        / safe_depth[:, None]
    )

    return pixels, depth


# --------------------------------------------------
# Select court points that are initially visible
# --------------------------------------------------

def get_visible_samples(
    samples,
    H,
    image_shape,
    reference
):

    height, width = image_shape[:2]

    pixels, depths = project_points(
        samples,
        H
    )

    _, reference_depth = project_points(
        np.array([reference]),
        H
    )

    valid = (
        np.isfinite(pixels).all(axis=1)
        & (depths * reference_depth[0] > 0)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )

    return samples[valid]


# --------------------------------------------------
# Adjust the initial homography
#
# Parameters describe a small projective correction
# in normalized image coordinates.
# --------------------------------------------------

def adjusted_homography(params, H_initial, width, height):

    correction = np.array([
        [1 + params[0], params[1], params[2]],
        [params[3], 1 + params[4], params[5]],
        [params[6], params[7], 1]
    ])

    normalize = np.array([
        [1 / width, 0, -0.5],
        [0, 1 / height, -0.5],
        [0, 0, 1]
    ])

    return (
        np.linalg.inv(normalize)
        @ correction
        @ normalize
        @ H_initial
    )


# --------------------------------------------------
# Measure distance from projected points
# to the white markings
# --------------------------------------------------

def line_errors(pixels, distance_map):

    height, width = distance_map.shape

    x = pixels[:, 0]
    y = pixels[:, 1]

    clipped_x = np.clip(x, 0, width - 1)
    clipped_y = np.clip(y, 0, height - 1)

    distances = map_coordinates(
        distance_map,
        [clipped_y, clipped_x],
        order=1,
        mode="nearest"
    )

    # Penalize points that leave the image.
    # Otherwise the optimizer could improve its score
    # simply by moving incorrect court lines offscreen.

    outside = np.hypot(
        x - clipped_x,
        y - clipped_y
    )

    return distances + outside


# --------------------------------------------------
# Optimize court alignment
# --------------------------------------------------

def optimize_court(image, solution, predictions):

    H_initial = solution["H"]

    height, width = image.shape[:2]

    mask, distance_map = create_distance_map(
        image
    )

    names = solution["inliers"]

    anchor_court = np.array([
        LANDMARKS[name]
        for name in names
    ], dtype=float)

    anchor_image = np.array([
        predictions[name]["point"]
        for name in names
    ], dtype=float)

    reference = np.mean(
        anchor_court,
        axis=0
    )

    samples = sample_court_lines()

    samples = get_visible_samples(
        samples,
        H_initial,
        image.shape,
        reference
    )

    if len(samples) < 20:

        print("Not enough visible court samples.")

        return H_initial, mask

    initial_pixels, initial_depths = project_points(
        samples,
        H_initial
    )

    # Focus optimization on lines that are at least
    # reasonably close to an observed white marking.

    initial_errors = line_errors(
        initial_pixels,
        distance_map
    )

    keep = initial_errors < 30

    samples = samples[keep]
    initial_pixels = initial_pixels[keep]
    initial_depths = initial_depths[keep]

    if len(samples) < 20:

        print("Not enough supported court samples.")

        return H_initial, mask

    def residuals(params):

        H = adjusted_homography(
            params,
            H_initial,
            width,
            height
        )

        pixels, depths = project_points(
            samples,
            H
        )

        invalid = (
            (depths * initial_depths <= 0)
            | (~np.isfinite(pixels).all(axis=1))
        )

        pixels = np.nan_to_num(
            pixels,
            nan=1e6,
            posinf=1e6,
            neginf=-1e6
        )

        errors = line_errors(
            pixels,
            distance_map
        )

        errors[invalid] = 1000

        # Preserve agreement with accepted landmarks.

        projected_anchors, _ = project_points(
            anchor_court,
            H
        )

        anchor_errors = (
            projected_anchors - anchor_image
        ).ravel()

        anchor_errors = np.nan_to_num(
            anchor_errors,
            nan=1000,
            posinf=1000,
            neginf=-1000
        )

        # Balance the landmark constraint against
        # the number of sampled court-line points.

        anchor_weight = np.sqrt(
            len(samples) / len(anchor_court)
        ) * 1.0

        # Discourage unnecessarily large adjustments.

        regularization = params * 50

        return np.concatenate([
            errors,
            anchor_errors * anchor_weight,
            regularization
        ])

    initial_params = np.zeros(8)

    print(f"Optimizing with {len(samples)} court samples")

    before_error = np.mean(
        line_errors(
            initial_pixels,
            distance_map
        )
    )

    result = least_squares(
        residuals,
        initial_params,
        bounds=(-0.10, 0.10),
        loss="soft_l1",
        f_scale=10,
        diff_step=0.001,
        max_nfev=150
    )

    H_optimized = adjusted_homography(
        result.x,
        H_initial,
        width,
        height
    )

    final_pixels, final_depths = project_points(
        samples,
        H_optimized
    )

    after_error = np.mean(
        line_errors(
            final_pixels,
            distance_map
        )
    )

    print()
    print("COURT ALIGNMENT RESULTS")
    print(f"Before: {before_error:.2f}px")
    print(f"After:  {after_error:.2f}px")

    valid = (
        np.isfinite(H_optimized).all()
        and np.isfinite(final_pixels).all()
        and np.all(final_depths * initial_depths > 0)
        and after_error < before_error
    )

    if not valid:

        print("Rejected optimization. Keeping original.")

        return H_initial, mask

    if before_error > 0:

        improvement = (
            (before_error - after_error)
            / before_error
            * 100
        )

        print(f"Alignment improvement: {improvement:.1f}%")

    return H_optimized, mask


# --------------------------------------------------
# Evaluate against manually labeled landmarks
# --------------------------------------------------

def evaluate_manual(H, manual):

    names = [
        name for name in manual
        if name in LANDMARKS
    ]

    court_points = np.array([
        LANDMARKS[name]
        for name in names
    ])

    actual = np.array([
        manual[name]
        for name in names
    ])

    predicted, _ = project_points(
        court_points,
        H
    )

    errors = np.linalg.norm(
        predicted - actual,
        axis=1
    )

    return np.mean(errors)


# --------------------------------------------------
# Visualization
# --------------------------------------------------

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

    image = cv2.imread(args.image)

    if image is None:
        raise ValueError("Could not read image.")

    model = YOLO(args.model)

    predictions = predict_landmarks(
        model,
        image,
        args.confidence
    )

    solution = select_best_homography(
        predictions,
        args.ransac
    )

    if solution is None:
        raise ValueError("No initial homography found.")

    H_initial = solution["H"]

    H_optimized, mask = optimize_court(
        image,
        solution,
        predictions
    )

    optimized_solution = dict(solution)

    optimized_solution["H"] = H_optimized

    # Compare both estimates against manual labels

    label_path = Path(
        "dataset/court_landmarks/labels"
    ) / (Path(args.image).stem + ".npz")

    if label_path.exists():

        manual = load_manual_points(
            label_path
        )

        original_error = evaluate_manual(
            H_initial,
            manual
        )

        optimized_error = evaluate_manual(
            H_optimized,
            manual
        )

        print()
        print("MANUAL GROUND TRUTH COMPARISON")
        print(f"Before: {original_error:.2f}px")
        print(f"After:  {optimized_error:.2f}px")

    # Draw both reconstructed courts

    original_image = draw_refined_court(
        image,
        solution
    )

    optimized_image = draw_refined_court(
        image,
        optimized_solution
    )

    add_title(
        original_image,
        "Original court reconstruction"
    )

    add_title(
        optimized_image,
        "Optimized court reconstruction"
    )

    comparison = np.hstack([
        original_image,
        optimized_image
    ])

    output_dir = Path("output-videos")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(output_dir / "optimized_court_comparison.jpg"),
        comparison
    )

    cv2.imwrite(
        str(output_dir / "optimization_mask.jpg"),
        mask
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
        "Court Alignment Optimization",
        display
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default=(
            "dataset/court_pose/images/"
            "val/frame_0065.jpg"
        )
    )

    parser.add_argument(
        "--model",
        default=(
            "runs/court_pose/first_model/"
            "weights/best.pt"
        )
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--ransac",
        type=float,
        default=25
    )

    main(parser.parse_args())
