import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_court_model import (
    predict_landmarks,
    LANDMARKS
)

from refine_court_geometry import (
    select_best_homography
)

from automatic_court_mapper import (
    draw_mapping
)


MODEL_PATH = (
    "runs/court_pose/first_model/weights/best.pt"
)


# --------------------------------------------------
# Track court landmarks between consecutive frames
# --------------------------------------------------

def track_landmarks(
    previous_gray,
    current_gray,
    previous_points
):

    if not previous_points:
        return {}

    names = list(previous_points.keys())

    old_points = np.array([
        previous_points[name]["point"]
        for name in names
    ], dtype=np.float32).reshape(-1, 1, 2)

    lk_params = dict(
        winSize=(31, 31),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01
        )
    )

    # Track forward into the current frame

    new_points, status_forward, error = (
        cv2.calcOpticalFlowPyrLK(
            previous_gray,
            current_gray,
            old_points,
            None,
            **lk_params
        )
    )

    if new_points is None:
        return {}

    # Track backward to verify the result

    backward_points, status_backward, _ = (
        cv2.calcOpticalFlowPyrLK(
            current_gray,
            previous_gray,
            new_points,
            None,
            **lk_params
        )
    )

    if backward_points is None:
        return {}

    # A reliably tracked point should return
    # approximately to its original position.

    fb_error = np.linalg.norm(
        old_points.reshape(-1, 2)
        - backward_points.reshape(-1, 2),
        axis=1
    )

    tracked = {}

    height, width = current_gray.shape

    for i, name in enumerate(names):

        if not status_forward[i, 0]:
            continue

        if not status_backward[i, 0]:
            continue

        if fb_error[i] > 2.5:
            continue

        x, y = new_points[i, 0]

        if not np.isfinite([x, y]).all():
            continue

        if not (0 <= x < width and 0 <= y < height):
            continue

        confidence = (
            previous_points[name]["confidence"]
            * 0.98
        )

        tracked[name] = {
            "point": np.array([x, y]),
            "confidence": confidence,
            "source": "tracked",
            "age": previous_points[name].get("age", 0) + 1
        }

    return tracked


# --------------------------------------------------
# Combine newly detected and tracked landmarks
# --------------------------------------------------

def merge_landmarks(
    detected,
    tracked,
    max_disagreement=35,
    max_age=15
):

    combined = {}

    names = set(detected) | set(tracked)

    for name in names:

        detection = detected.get(name)
        tracking = tracked.get(name)

        if tracking is not None:

            if tracking.get("age", 0) > max_age:
                tracking = None

        # Both methods found the landmark

        if detection is not None and tracking is not None:

            distance = np.linalg.norm(
                detection["point"] - tracking["point"]
            )

            if distance <= max_disagreement:

                # Agreement between both methods.
                # Favor optical flow for stability.

                point = (
                    0.35 * detection["point"]
                    + 0.65 * tracking["point"]
                )

                combined[name] = {
                    "point": point,
                    "confidence": max(
                        detection["confidence"],
                        tracking["confidence"]
                    ),
                    "source": "combined",
                    "age": 0
                }

            elif tracking["confidence"] >= 0.25:

                # Large disagreement:
                # temporarily favor the tracked landmark.

                combined[name] = tracking.copy()

            else:

                combined[name] = {
                    **detection,
                    "source": "detected",
                    "age": 0
                }

        # Only YOLO found the landmark

        elif detection is not None:

            combined[name] = {
                **detection,
                "source": "detected",
                "age": 0
            }

        # Only optical flow found the landmark

        elif tracking is not None:

            if tracking["confidence"] >= 0.15:

                combined[name] = tracking.copy()

    return combined


# --------------------------------------------------
# Find the strongest mapping
# --------------------------------------------------

def choose_mapping(detected, combined, ransac):

    detected_solution = select_best_homography(
        detected,
        ransac
    )

    combined_solution = select_best_homography(
        combined,
        ransac
    )

    if combined_solution is not None:

        if detected_solution is None:

            return combined_solution, combined, "Temporal"

        if (
            combined_solution["score"]
            >= detected_solution["score"]
        ):

            return combined_solution, combined, "Temporal"

    if detected_solution is not None:

        return detected_solution, detected, "YOLO"

    return None, {}, "Unavailable"


# --------------------------------------------------
# Main video processing
# --------------------------------------------------

def main(args):

    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.video_path)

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

    Path(args.output).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise ValueError(
            "Could not create output video."
        )

    previous_gray = None
    previous_points = {}

    frame_num = 0

    mapped_frames = 0
    temporal_frames = 0
    yolo_frames = 0
    provisional_frames = 0

    saved_frames = []
    saved_homographies = []
    saved_inlier_counts = []
    saved_sources = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # ------------------------------------------
        # Stage 1: Fresh YOLO predictions
        # ------------------------------------------

        detected = predict_landmarks(
            model,
            frame,
            args.confidence
        )

        for prediction in detected.values():

            prediction["source"] = "detected"
            prediction["age"] = 0

        # ------------------------------------------
        # Stage 2: Track previous landmarks
        # ------------------------------------------

        tracked = {}

        if previous_gray is not None:

            tracked = track_landmarks(
                previous_gray,
                gray,
                previous_points
            )

        # ------------------------------------------
        # Stage 3: Combine predictions
        # ------------------------------------------

        combined = merge_landmarks(
            detected,
            tracked,
            max_disagreement=args.max_disagreement,
            max_age=args.max_age
        )

        # Periodically discard old tracking state.
        # This limits the accumulation of drift.

        if frame_num % args.reset_interval == 0:

            combined = detected.copy()

        # ------------------------------------------
        # Stage 4: Choose strongest homography
        # ------------------------------------------

        solution, used_points, source = choose_mapping(
            detected,
            combined,
            args.ransac
        )

        if solution is not None:

            solution = dict(solution)

            solution["source"] = source
            solution["optimization"] = None

            mapped_frames += 1

            if source == "Temporal":
                temporal_frames += 1
            else:
                yolo_frames += 1

            inliers = solution["inliers"]

            if len(inliers) == 4:

                provisional_frames += 1

            # Only propagate accepted landmarks
            # into the next frame.

            previous_points = {
                name: used_points[name].copy()
                for name in inliers
            }

            saved_frames.append(frame_num)

            saved_homographies.append(
                solution["H"]
            )

            saved_inlier_counts.append(
                len(inliers)
            )

            saved_sources.append(source)

        else:

            previous_points = {}

        # ------------------------------------------
        # Stage 5: Draw the estimated court
        # ------------------------------------------

        output = draw_mapping(
            frame,
            solution,
            used_points if solution else detected
        )

        # Extra diagnostic information

        cv2.rectangle(
            output,
            (0, 100),
            (min(width, 1100), 155),
            (0, 0, 0),
            -1
        )

        status = (
            f"Frame {frame_num} | "
            f"YOLO: {len(detected)} | "
            f"Tracked: {len(tracked)} | "
            f"Source: {source}"
        )

        cv2.putText(
            output,
            status,
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        writer.write(output)

        previous_gray = gray

        frame_num += 1

        if frame_num % 25 == 0:

            print(
                f"Processed {frame_num}/{total}"
            )

    cap.release()
    writer.release()

    # Save court-to-image homographies for
    # future integration with TrackNet.

    np.savez(
        str(Path(args.output).with_suffix(".npz")),

        frames=np.array(
            saved_frames,
            dtype=int
        ),

        homographies=np.array(
            saved_homographies,
            dtype=float
        ).reshape(-1, 3, 3),

        inlier_counts=np.array(
            saved_inlier_counts
        ),

        sources=np.array(
            saved_sources
        )
    )

    print("\nTEMPORAL MAPPING RESULTS")

    print(f"Total frames: {frame_num}")
    print(f"Mapped frames: {mapped_frames}")
    print(f"Temporal frames: {temporal_frames}")
    print(f"YOLO-only frames: {yolo_frames}")
    print(f"Four-point estimates: {provisional_frames}")

    if frame_num:

        print(
            f"Mapping coverage: "
            f"{100 * mapped_frames / frame_num:.1f}%"
        )

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--output",
        default="output-videos/temporal_court.mp4"
    )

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
        "--max_disagreement",
        type=float,
        default=35
    )

    parser.add_argument(
        "--max_age",
        type=int,
        default=15
    )

    parser.add_argument(
        "--reset_interval",
        type=int,
        default=30
    )

    args = parser.parse_args()

    if args.reset_interval <= 0:
        parser.error("--reset_interval must be positive")

    main(args)
