import argparse
from pathlib import Path

import cv2
import numpy as np

from scipy.optimize import least_squares
from ultralytics import YOLO

from evaluate_court_model import (
    LANDMARKS,
    COURT_LINES,
    LEFT,
    RIGHT,
    CENTER,
    LENGTH,
    NET,
    FAR_SERVICE,
    NEAR_SERVICE,
    predict_landmarks,
    load_manual_points,
    project_line
)

from refine_court_geometry import (
    select_best_homography
)

from refine_white_lines import (
    refine_predictions
)

from optimize_court_alignment import (
    create_distance_map,
    project_points,
    adjusted_homography,
    line_errors
)


MODEL_PATH = (
    "runs/court_pose/first_model/weights/best.pt"
)


# --------------------------------------------------
# Singles court geometry used for optimization
#
# Exclude doubles sidelines and the net.
# We can still draw them in the final visualization.
# --------------------------------------------------

SINGLES_LINES = [
    ((LEFT, 0), (LEFT, LENGTH)),
    ((RIGHT, 0), (RIGHT, LENGTH)),

    ((LEFT, 0), (RIGHT, 0)),
    ((LEFT, LENGTH), (RIGHT, LENGTH)),

    ((LEFT, FAR_SERVICE), (RIGHT, FAR_SERVICE)),
    ((LEFT, NEAR_SERVICE), (RIGHT, NEAR_SERVICE)),

    ((CENTER, FAR_SERVICE), (CENTER, NEAR_SERVICE))
]


# --------------------------------------------------
# Sample points along singles court markings
# --------------------------------------------------

def sample_singles_lines():

    points = []

    for start, end in SINGLES_LINES:

        start = np.array(start, dtype=float)
        end = np.array(end, dtype=float)

        length = np.linalg.norm(end - start)

        count = max(
            2,
            int(np.ceil(length / 0.15)) + 1
        )

        for t in np.linspace(0, 1, count):

            points.append(
                start + t * (end - start)
            )

    return np.unique(
        np.round(points, 5),
        axis=0
    )


# --------------------------------------------------
# Restrict optimization to the area supported
# by accepted landmarks
# --------------------------------------------------

def supported_samples(solution):

    court_points = np.array([
        LANDMARKS[name]
        for name in solution["inliers"]
    ], dtype=np.float32)

    hull = cv2.convexHull(court_points)

    samples = sample_singles_lines()

    supported = []

    for point in samples:

        distance = cv2.pointPolygonTest(
            hull,
            tuple(map(float, point)),
            True
        )

        # Allow a small extension outside the hull,
        # but don't optimize distant court regions.

        if distance >= -0.75:
            supported.append(point)

    return np.array(
        supported,
        dtype=float
    ).reshape(-1, 2)


# --------------------------------------------------
# Conservative court alignment optimization
# --------------------------------------------------

def optimize_local_court(image, solution, predictions):

    H_initial = solution["H"]

    height, width = image.shape[:2]

    mask, distance_map = create_distance_map(image)

    distance_map = distance_map.astype(np.float64)

    names = solution["inliers"]

    anchor_court = np.array([
        LANDMARKS[name]
        for name in names
    ], dtype=float)

    anchor_image = np.array([
        predictions[name]["point"]
        for name in names
    ], dtype=float)

    samples = supported_samples(solution)

    if len(samples) < 20:

        return H_initial, None

    pixels, depths = project_points(
        samples,
        H_initial
    )

    reference = np.mean(anchor_court, axis=0)

    _, reference_depth = project_points(
        np.array([reference]),
        H_initial
    )

    visible = (
        np.isfinite(pixels).all(axis=1)
        & (depths * reference_depth[0] > 0)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )

    samples = samples[visible]

    if len(samples) < 20:

        return H_initial, None

    pixels, depths = project_points(
        samples,
        H_initial
    )

    # Don't associate projected lines with white
    # markings that are too far away.

    errors = line_errors(
        pixels,
        distance_map
    )

    keep = errors < 30

    samples = samples[keep]

    if len(samples) < 20:

        return H_initial, None

    initial_pixels, initial_depths = project_points(
        samples,
        H_initial
    )

    initial_anchors, anchor_depths = project_points(
        anchor_court,
        H_initial
    )

    before = float(np.mean(
        line_errors(
            initial_pixels,
            distance_map
        )
    ))

    anchor_weight = np.sqrt(
        len(samples) / len(anchor_court)
    )

    def residuals(params):

        H = adjusted_homography(
            params,
            H_initial,
            width,
            height
        )

        projected, depths = project_points(
            samples,
            H
        )

        anchors, new_anchor_depths = project_points(
            anchor_court,
            H
        )

        valid = (
            np.isfinite(projected).all()
            and np.isfinite(anchors).all()
            and np.all(depths * initial_depths > 0)
            and np.all(
                new_anchor_depths * anchor_depths > 0
            )
        )

        if not valid:

            return np.full(
                len(samples) + 2 * len(names) + 8,
                1000.0
            )

        marking_errors = line_errors(
            projected,
            distance_map
        )

        landmark_errors = (
            anchors - anchor_image
        ).ravel()

        # Strongly preserve the known landmark
        # identities and discourage large changes.

        return np.concatenate([
            marking_errors,
            landmark_errors * anchor_weight,
            params * 100
        ])

    result = least_squares(
        residuals,
        np.zeros(8),
        bounds=(-0.04, 0.04),
        loss="soft_l1",
        f_scale=8,
        max_nfev=60
    )

    H_new = adjusted_homography(
        result.x,
        H_initial,
        width,
        height
    )

    final_pixels, final_depths = project_points(
        samples,
        H_new
    )

    final_anchors, final_anchor_depths = project_points(
        anchor_court,
        H_new
    )

    if not (
        np.isfinite(H_new).all()
        and np.isfinite(final_pixels).all()
        and np.isfinite(final_anchors).all()
        and np.all(final_depths * initial_depths > 0)
        and np.all(
            final_anchor_depths * anchor_depths > 0
        )
    ):

        return H_initial, None

    after = float(np.mean(
        line_errors(
            final_pixels,
            distance_map
        )
    ))

    anchor_movement = np.linalg.norm(
        final_anchors - initial_anchors,
        axis=1
    )

    # Reject optimization if it moves the
    # accepted landmarks too aggressively.

    if (
        after >= before
        or np.max(anchor_movement) > 20
    ):

        return H_initial, None

    stats = {
        "before": before,
        "after": after,
        "samples": len(samples)
    }

    return H_new, stats


# --------------------------------------------------
# Main automatic court-mapping pipeline
# --------------------------------------------------

def map_court(model, image, confidence=0.25, ransac=25):

    # Stage 1: Neural network predictions

    raw = predict_landmarks(
        model,
        image,
        confidence
    )

    # Exclude landmark types not represented
    # in our courtside training annotations.

    excluded = {
        "far_left_doubles_baseline",
        "near_left_doubles_baseline"
    }

    raw = {
        name: prediction
        for name, prediction in raw.items()
        if name not in excluded
    }


    # Stage 2: Refine landmarks using white lines

    refined = refine_predictions(
        image,
        raw,
        radius=45,
        max_shift=20
    )

    # Stage 3: Evaluate raw and refined homographies

    raw_solution = select_best_homography(
        raw,
        ransac
    )

    refined_solution = select_best_homography(
        refined,
        ransac
    )

    solution = raw_solution

    chosen_predictions = raw

    source = "Raw landmarks"

    # Compare the two candidates against the
    # ORIGINAL model predictions so that moving
    # a landmark does not automatically improve
    # its own evaluation score.

    if refined_solution is not None:

        from refine_court_geometry import (
            score_homography
        )

        evaluation = score_homography(
            refined_solution["H"],
            raw,
            ransac
        )

        if evaluation is not None:

            if (
                raw_solution is None
                or evaluation["score"]
                >= raw_solution["score"]
            ):

                solution = dict(refined_solution)

                solution.update(evaluation)

                source = "Refined landmarks"

    if solution is None:

        return None, raw

    solution = dict(solution)

    solution["source"] = source

    solution["initial_H"] = solution["H"].copy()

    solution["raw_H"] = (
        raw_solution["H"].copy()
        if raw_solution is not None
        else None
    )

    # Stage 4: Constrained alignment to
    # actual singles court markings

    H, stats = optimize_local_court(
        image,
        solution,
        chosen_predictions
    )

    solution["H"] = H

    solution["optimization"] = stats

    return solution, raw


# --------------------------------------------------
# Draw the resulting court
#
# Bright green = locally supported geometry
# Orange = extrapolated geometry
# --------------------------------------------------

def draw_mapping(image, solution, predictions):

    output = image.copy()

    height, width = image.shape[:2]

    if solution is None:

        status = "Court mapping unavailable"

        inliers = []

    else:

        H = solution["H"]

        inliers = solution["inliers"]

        supported = np.array([
            LANDMARKS[name]
            for name in inliers
        ], dtype=np.float32)

        hull = cv2.convexHull(supported)

        reference = np.mean(
            supported,
            axis=0
        )

        for start, end in SINGLES_LINES:

            start = np.array(start, dtype=float)
            end = np.array(end, dtype=float)

            # Draw small segments so supported
            # and extrapolated portions can
            # be distinguished individually.

            length = np.linalg.norm(end - start)

            count = max(
                1,
                int(np.ceil(length / 0.5))
            )

            for i in range(count):

                a = start + (
                    i / count
                ) * (end - start)

                b = start + (
                    (i + 1) / count
                ) * (end - start)

                midpoint = (a + b) / 2

                distance = cv2.pointPolygonTest(
                    hull,
                    tuple(map(float, midpoint)),
                    True
                )

                projected = project_line(
                    a, b, H, reference
                )

                if projected is None:
                    continue

                p1, p2 = projected

                visible, p1, p2 = cv2.clipLine(
                    (0, 0, width, height),
                    p1,
                    p2
                )

                if not visible:
                    continue

                if distance >= -0.75:

                    color = (0, 255, 0)
                    thickness = 4

                else:

                    color = (0, 165, 255)
                    thickness = 2

                cv2.line(
                    output,
                    p1,
                    p2,
                    color,
                    thickness,
                    cv2.LINE_AA
                )

        status = (
            f"{solution['source']} | "
            f"{len(inliers)} inliers"
        )

        if solution["optimization"] is not None:

            status += " | Optimized"

        if len(inliers) == 4:

            status += " | Provisional"

    # Draw original predictions

    for name, prediction in predictions.items():

        point = tuple(
            np.round(
                prediction["point"]
            ).astype(int)
        )

        color = (
            (0, 255, 255)
            if name in inliers
            else (0, 0, 255)
        )

        cv2.circle(
            output,
            point,
            6,
            color,
            -1
        )

    # Status information

    cv2.rectangle(
        output,
        (0, 0),
        (min(width, 1000), 100),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        status,
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "Green: supported region | Orange: extrapolation",
        (20, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return output


# --------------------------------------------------
# Evaluate reconstruction against manual labels
# --------------------------------------------------

def manual_error(H, manual):

    if H is None or not manual:
        return None

    names = [
        name for name in manual
        if name in LANDMARKS
    ]

    if not names:
        return None

    court = np.array([
        LANDMARKS[name]
        for name in names
    ])

    actual = np.array([
        manual[name]
        for name in names
    ])

    predicted, depths = project_points(court, H)

    if (
        not np.isfinite(predicted).all()
        or np.any(np.abs(depths) < 1e-9)
    ):

        return None

    return float(np.mean(
        np.linalg.norm(
            predicted - actual,
            axis=1
        )
    ))


# --------------------------------------------------
# Image mode
# --------------------------------------------------

def process_image(model, args):

    image = cv2.imread(args.input)

    if image is None:
        raise ValueError("Could not read image.")

    solution, predictions = map_court(
        model,
        image,
        args.confidence,
        args.ransac
    )

    output = draw_mapping(
        image,
        solution,
        predictions
    )

    output_path = (
        args.output
        or "output-videos/automatic_mapping.jpg"
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(output_path, output)

    if solution is not None:

        print("\nCOURT MAPPING RESULTS")

        print(
            f"Inliers: {len(solution['inliers'])}"
        )

        print(
            f"Selected group: {solution['group']}"
        )

        print(
            f"Source: {solution['source']}"
        )

        print(
            f"Optimization: {solution['optimization']}"
        )

        # Save the final homography for
        # future bounce-time mapping.

        np.savez(
            str(Path(output_path).with_suffix(".npz")),
            H_court_to_image=solution["H"],
            inliers=np.array(solution["inliers"])
        )

        print("\nCourt-to-image homography:")

        print(solution["H"])

    else:

        print("No usable court mapping found.")

    print(f"\nSaved: {output_path}")

    scale = min(
        1.0,
        1400 / image.shape[1]
    )

    display = cv2.resize(
        output,
        None,
        fx=scale,
        fy=scale
    )

    cv2.imshow("Automatic Court Mapper", display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --------------------------------------------------
# Video mode
# --------------------------------------------------

def process_video(model, args):

    cap = cv2.VideoCapture(args.input)

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    output_path = (
        args.output
        or "output-videos/automatic_mapping.mp4"
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise ValueError("Could not create video.")

    frame_num = 0
    mapped = 0
    optimized = 0

    frame_numbers = []
    homographies = []
    inlier_counts = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        solution, predictions = map_court(
            model,
            frame,
            args.confidence,
            args.ransac
        )

        output = draw_mapping(
            frame,
            solution,
            predictions
        )

        if solution is not None:

            mapped += 1

            frame_numbers.append(frame_num)

            homographies.append(solution["H"])

            inlier_counts.append(
                len(solution["inliers"])
            )

            if solution["optimization"] is not None:

                optimized += 1

        writer.write(output)

        frame_num += 1

        if frame_num % 25 == 0:

            print(
                f"Processed {frame_num}/{total}"
            )

    cap.release()
    writer.release()

    # Save automatically generated homographies
    # for integration with the ball tracker.

    np.savez(
        str(Path(output_path).with_suffix(".npz")),
        frames=np.array(frame_numbers),
        homographies=np.array(
            homographies,
            dtype=float
        ).reshape(-1, 3, 3),
        inlier_counts=np.array(inlier_counts)
    )

    print("\nVIDEO RESULTS")

    print(f"Total frames: {frame_num}")

    print(f"Mapped frames: {mapped}")

    print(f"Optimized frames: {optimized}")

    if frame_num:

        print(
            f"Mapping coverage: "
            f"{100 * mapped / frame_num:.1f}%"
        )

    print(f"Saved: {output_path}")


# --------------------------------------------------
# Validation mode
# --------------------------------------------------

def validate(model, args):

    directory = Path(
        "dataset/court_pose/images/val"
    )

    labels = Path(
        "dataset/court_landmarks/labels"
    )

    before_errors = []
    after_errors = []

    total = 0
    mapped = 0

    print(
        f"\n{'Image':22s}"
        f"{'Original':>12s}"
        f"{'Final':>12s}"
    )

    for path in sorted(directory.iterdir()):

        if path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:

            continue

        label_path = labels / (
            path.stem + ".npz"
        )

        if not label_path.exists():
            continue

        image = cv2.imread(str(path))

        if image is None:
            continue

        total += 1

        manual = load_manual_points(label_path)

        solution, _ = map_court(
            model,
            image,
            args.confidence,
            args.ransac
        )

        if solution is None:

            print(f"{path.name:22s} NO MAPPING")

            continue

        mapped += 1

        before = manual_error(
            solution["raw_H"],
            manual
        )

        after = manual_error(
            solution["H"],
            manual
        )

        if before is None or after is None:

            print(f"{path.name:22s} UNPAIRED")

            continue

        before_errors.append(before)
        after_errors.append(after)

        print(
            f"{path.name:22s}"
            f"{before:10.2f}px"
            f"{after:10.2f}px"
        )

    print("\nVALIDATION SUMMARY")

    print(f"Images evaluated: {total}")

    print(f"Images mapped: {mapped}")

    print(f"Paired comparisons: {len(before_errors)}")

    if before_errors:

        before = np.mean(before_errors)
        after = np.mean(after_errors)

        print(f"Mean original error: {before:.2f}px")
        print(f"Mean final error:    {after:.2f}px")

        if before > 0:

            print(
                f"Improvement: "
                f"{100 * (before - after) / before:.1f}%"
            )


# --------------------------------------------------
# Command line interface
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--input")

    parser.add_argument("--output")

    parser.add_argument(
        "--model",
        default=MODEL_PATH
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

    parser.add_argument(
        "--validate",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.validate and not args.input:

        parser.error(
            "Provide --input or --validate"
        )

    model = YOLO(args.model)

    if args.validate:

        validate(model, args)

    elif Path(args.input).suffix.lower() in [
        ".jpg", ".jpeg", ".png"
    ]:

        process_image(model, args)

    else:

        process_video(model, args)
