import argparse
from pathlib import Path
from validate_court_geometry import validate_geometry
from perspective_court_mapper import correct_perspective

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_court_model import predict_landmarks

from temporal_court_mapper import (
    track_landmarks,
    merge_landmarks,
    choose_mapping
)

from automatic_court_mapper import draw_mapping


MODEL_PATH = "runs/court_pose/first_model/weights/best.pt"

EXCLUDED_LANDMARKS = {
    "far_left_doubles_baseline"
}


def main(args):

    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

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
        raise ValueError("Could not create output video.")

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

        # Stage 1: Detect court landmarks

        detected = predict_landmarks(
            model,
            frame,
            args.confidence
        )

        # Exclude untrained landmark types

        detected = {
            name: prediction
            for name, prediction in detected.items()
            if name not in EXCLUDED_LANDMARKS
        }

        for prediction in detected.values():

            prediction["source"] = "detected"
            prediction["age"] = 0

        # Stage 2: Track previous landmarks

        tracked = {}

        if previous_gray is not None:

            tracked = track_landmarks(
                previous_gray,
                gray,
                previous_points
            )

        # Stage 3: Combine YOLO and optical flow

        combined = merge_landmarks(
            detected,
            tracked,
            max_disagreement=args.max_disagreement,
            max_age=args.max_age
        )

        if frame_num % args.reset_interval == 0:

            combined = detected.copy()

        # Stage 4: Select the strongest homography

        solution, used_points, source = choose_mapping(
            detected,
            combined,
            args.ransac
        )
	        # Correct perspective using observed court lines
        if solution is not None:

            H_corrected, accepted = correct_perspective(
                frame,
                solution,
                used_points
            )

            if accepted:

                valid, _ = validate_geometry(
                    H_corrected,
                    solution["inliers"],
                    frame.shape
                )

                if valid:

                    solution = dict(solution)
                    solution["H"] = H_corrected

                    source += " + Perspective"

        # Reject geometrically invalid mappings
        if solution is not None:

            valid, reason = validate_geometry(
                solution["H"],
                solution["inliers"],
                frame.shape
            )

            if not valid:

                print(f"Frame {frame_num}: {reason}")

                solution = None
                used_points = {}
                source = "Rejected"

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

        # Stage 5: Draw court reconstruction

        output = draw_mapping(
            frame,
            solution,
            used_points if solution else detected
        )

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

    # Save homographies for future ball mapping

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

    print("\nVISIBILITY-AWARE MAPPING RESULTS")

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
        default="output-videos/courtside_1_visibility.mp4"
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
