import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_court_model import (
    predict_landmarks,
    load_manual_points
)

from refine_court_geometry import (
    select_best_homography,
    draw_refined_court
)

from refine_white_lines import (
    refine_predictions,
    white_line_mask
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


def draw_predictions(
    image,
    predictions,
    solution
):

    inliers = (
        solution["inliers"]
        if solution is not None
        else []
    )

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
            image,
            point,
            7,
            color,
            -1
        )


def evaluate_errors(
    manual,
    predictions,
    refined
):

    before_errors = []
    after_errors = []

    print("\nLANDMARK REFINEMENT RESULTS")
    print("-" * 75)

    for name, actual in manual.items():

        if name not in predictions:
            continue

        before = np.linalg.norm(
            predictions[name]["point"] - actual
        )

        after = np.linalg.norm(
            refined[name]["point"] - actual
        )

        before_errors.append(before)
        after_errors.append(after)

        print(
            f"{name:32s} "
            f"{before:6.1f}px -> "
            f"{after:6.1f}px"
        )

    if before_errors:

        print("-" * 75)

        print(
            f"Matched landmarks: {len(before_errors)}"
        )

        print(
            f"Mean original error: "
            f"{np.mean(before_errors):.2f}px"
        )

        print(
            f"Mean refined error: "
            f"{np.mean(after_errors):.2f}px"
        )


def main(args):

    model = YOLO(args.model)

    image = cv2.imread(args.image)

    if image is None:
        raise ValueError("Could not read image.")

    # Original neural network predictions

    predictions = predict_landmarks(
        model,
        image,
        args.confidence
    )

    # Refine using visible white lines

    refined = refine_predictions(
        image,
        predictions,
        radius=args.radius,
        max_shift=args.max_shift
    )

    changed = sum(
        prediction["refined"]
        for prediction in refined.values()
    )

    print(f"Predicted landmarks: {len(predictions)}")
    print(f"Refined landmarks: {changed}")

    # Original reconstruction

    original_solution = select_best_homography(
        predictions,
        args.ransac
    )

    original_image = draw_refined_court(
        image,
        original_solution
    )

    draw_predictions(
        original_image,
        predictions,
        original_solution
    )

    add_title(
        original_image,
        "Original neural network reconstruction"
    )

    # Refined reconstruction

    refined_solution = select_best_homography(
        refined,
        args.ransac
    )

    refined_image = draw_refined_court(
        image,
        refined_solution
    )

    draw_predictions(
        refined_image,
        refined,
        refined_solution
    )

    # Draw arrows showing how landmarks moved.

    for prediction in refined.values():

        if not prediction["refined"]:
            continue

        original = tuple(
            np.round(
                prediction["original_point"]
            ).astype(int)
        )

        updated = tuple(
            np.round(
                prediction["point"]
            ).astype(int)
        )

        cv2.arrowedLine(
            refined_image,
            original,
            updated,
            (255, 255, 0),
            2,
            tipLength=0.3
        )

    add_title(
        refined_image,
        "White-line refined reconstruction"
    )

    # Compare against original manual labels,
    # if this image has a saved label.

    label_path = Path(
        "dataset/court_landmarks/labels"
    ) / (Path(args.image).stem + ".npz")

    if label_path.exists():

        manual = load_manual_points(
            label_path
        )

        evaluate_errors(
            manual,
            predictions,
            refined
        )

    # Save side-by-side image

    comparison = np.hstack([
        original_image,
        refined_image
    ])

    output_path = Path(
        "output-videos/white_line_comparison.jpg"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(output_path),
        comparison
    )

    # Also save white pixel mask for debugging.

    cv2.imwrite(
        "output-videos/white_line_mask.jpg",
        white_line_mask(image)
    )

    print(f"\nSaved: {output_path}")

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
        "Court Line Refinement",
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

    parser.add_argument(
        "--radius",
        type=int,
        default=65
    )

    parser.add_argument(
        "--max_shift",
        type=int,
        default=35
    )

    main(parser.parse_args())
