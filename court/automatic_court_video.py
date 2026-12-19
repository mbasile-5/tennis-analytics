import argparse

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_court_model import (
    predict_landmarks
)

from refine_court_geometry import (
    select_best_homography,
    draw_refined_court
)


def main(args):

    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    writer = cv2.VideoWriter(
        args.output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create output video.")

    frame_num = 0
    mapped_frames = 0
    provisional_frames = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Predict court landmarks using YOUR weights

        predictions = predict_landmarks(
            model,
            frame,
            args.confidence
        )

        # Select the strongest court reconstruction

        solution = select_best_homography(
            predictions,
            args.ransac
        )

        output = frame.copy()

        if solution is not None:

            output = draw_refined_court(
                frame,
                solution
            )

            inliers = solution["inliers"]

            mapped_frames += 1

            # Four points are sufficient to fit a
            # homography, but not independently validate it.

            if len(inliers) == 4:
                provisional_frames += 1
                status = "Provisional court estimate"
            else:
                status = "Automatic court estimate"

            details = (
                f"Group: {solution['group']} | "
                f"Inliers: {len(inliers)}/{len(predictions)} | "
                f"Fit error: {solution['error']:.1f}px"
            )

        else:

            inliers = []

            status = "Court mapping unavailable"

            details = (
                f"Detected landmarks: {len(predictions)}"
            )

        # Draw all predicted landmarks

        for name, prediction in predictions.items():

            x, y = np.round(
                prediction["point"]
            ).astype(int)

            if name in inliers:

                # Yellow = accepted landmark
                color = (0, 255, 255)

            else:

                # Red = rejected landmark
                color = (0, 0, 255)

            cv2.circle(
                output,
                (x, y),
                7,
                color,
                -1
            )

        # Display debug information

        cv2.rectangle(
            output,
            (15, 15),
            (950, 125),
            (0, 0, 0),
            -1
        )

        lines = [
            f"Frame: {frame_num}",
            status,
            details
        ]

        for i, text in enumerate(lines):

            cv2.putText(
                output,
                text,
                (30, 45 + i * 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        writer.write(output)

        frame_num += 1

        if frame_num % 25 == 0:

            print(
                f"Processed {frame_num}/{total_frames}"
            )

    cap.release()
    writer.release()

    print()
    print(f"Total frames: {frame_num}")
    print(f"Mapped frames: {mapped_frames}")
    print(f"Four-point provisional frames: {provisional_frames}")

    if frame_num > 0:

        coverage = mapped_frames / frame_num * 100

        print(f"Mapping coverage: {coverage:.1f}%")

    print(f"Saved video: {args.output_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--model",
        default=(
            "runs/court_pose/first_model/"
            "weights/best.pt"
        )
    )

    parser.add_argument(
        "--output_path",
        default=(
            "output-videos/"
            "automatic_court_video.mp4"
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
        default=25.0
    )

    main(parser.parse_args())
