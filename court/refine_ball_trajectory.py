import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def load_positions(path):

    positions = {}

    with open(path) as file:

        for row in csv.DictReader(file):

            try:

                x = float(row["ball_x_img"])
                y = float(row["ball_y_img"])

                if np.isfinite([x, y]).all():

                    positions[int(row["frame"])] = (
                        np.array([x, y], dtype=float)
                    )

            except (ValueError, TypeError):
                continue

    return positions


def analyze_trajectory(positions):

    suspicious = {}
    frames = sorted(positions)

    for frame in frames:

        current = positions[frame]

        # Check for isolated tracking outliers
        # using observations before and after.

        previous = positions.get(frame - 1)
        following = positions.get(frame + 1)

        if previous is not None and following is not None:

            expected = (previous + following) / 2

            deviation = np.linalg.norm(
                current - expected
            )

            neighbor_distance = np.linalg.norm(
                following - previous
            )

            if (
                deviation > 60
                and deviation > 1.5 * neighbor_distance
            ):

                suspicious[frame] = "Isolated deviation"

        # Check for unusually large jumps.

        if previous is not None:

            movement = np.linalg.norm(
                current - previous
            )

            if movement > 200:

                suspicious[frame] = "Large jump"

        # Check for duplicated coordinates.

        if previous is not None:

            movement = np.linalg.norm(
                current - previous
            )

            if movement < 0.5:

                suspicious.setdefault(
                    frame,
                    "Repeated position"
                )

    return suspicious


def main(args):

    positions = load_positions(args.csv)

    suspicious = analyze_trajectory(positions)

    print("\nTRAJECTORY ANALYSIS")

    print(f"Ball detections: {len(positions)}")
    print(f"Suspicious detections: {len(suspicious)}")

    for frame, reason in sorted(suspicious.items()):

        print(f"Frame {frame}: {reason}")

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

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

    frame_num = 0

    detected_frames = 0
    missing_frames = 0

    while True:

        success, image = cap.read()

        if not success:
            break

        # Draw the most recent eight frames
        # of the raw ball trajectory.

        for f in range(max(0, frame_num - 8), frame_num):

            if f not in positions or f + 1 not in positions:
                continue

            a = positions[f]
            b = positions[f + 1]

            # Don't connect major discontinuities.

            if np.linalg.norm(b - a) > 200:
                continue

            color = (
                (0, 0, 255)
                if f in suspicious or f + 1 in suspicious
                else (0, 255, 0)
            )

            cv2.line(
                image,
                tuple(a.astype(int)),
                tuple(b.astype(int)),
                color,
                3,
                cv2.LINE_AA
            )

        # Draw current ball detection.

        if frame_num in positions:

            detected_frames += 1

            point = tuple(
                positions[frame_num].astype(int)
            )

            if frame_num in suspicious:

                color = (0, 0, 255)

                status = (
                    "SUSPICIOUS: "
                    + suspicious[frame_num]
                )

            else:

                color = (0, 255, 0)
                status = "Ball detected"

            cv2.circle(
                image,
                point,
                18,
                color,
                4
            )

        else:

            missing_frames += 1

            color = (0, 165, 255)
            status = "BALL NOT DETECTED"

        # Display diagnostic information.

        cv2.rectangle(
            image,
            (0, 0),
            (min(width, 1100), 120),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            image,
            f"Frame {frame_num} | {status}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

        cv2.putText(
            image,
            "Green: unflagged | Red: suspicious | Orange: missing",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        writer.write(image)

        frame_num += 1

    cap.release()
    writer.release()

    print("\nVIDEO SUMMARY")
    print(f"Total frames: {frame_num}")
    print(f"Detected frames: {detected_frames}")
    print(f"Missing frames: {missing_frames}")

    if frame_num:

        print(
            f"Detection coverage: "
            f"{100 * detected_frames / frame_num:.1f}%"
        )

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        default="dataset/videos/courtside_1.mov"
    )

    parser.add_argument(
        "--csv",
        default="output-videos/courtside_1_ball_coordinates.csv"
    )

    parser.add_argument(
        "--output",
        default="output-videos/courtside_1_ball_diagnostic.mp4"
    )

    main(parser.parse_args())
