import argparse
import os

import cv2
import numpy as np


def load_calibrations(calibration_dir):
    calibrations = []

    for filename in os.listdir(calibration_dir):
        if not filename.endswith(".npz"):
            continue

        path = os.path.join(
            calibration_dir,
            filename
        )

        data = np.load(
            path,
            allow_pickle=True
        )

        frame_num = int(
            data["frame"][0]
        )

        H_image_to_court = data["homography"]

        H_court_to_image = np.linalg.inv(
            H_image_to_court
        )

        court_points = data["court_points"]

        landmark_names = data[
            "landmark_names"
        ]

        calibrations.append({
            "frame": frame_num,
            "H": H_court_to_image,
            "court_points": court_points,
            "landmark_names": landmark_names
        })

    calibrations.sort(
        key=lambda c: c["frame"]
    )

    return calibrations


def find_nearest_calibration(
    frame_num,
    calibrations
):
    return min(
        calibrations,
        key=lambda c: abs(
            c["frame"] - frame_num
        )
    )


def project_court_points(
    court_points,
    H
):
    points = np.array(
        court_points,
        dtype=np.float32
    ).reshape(-1, 1, 2)

    projected = cv2.perspectiveTransform(
        points,
        H
    )

    return projected.reshape(-1, 2)


def draw_calibrated_region(
    frame,
    calibration
):
    output = frame.copy()

    projected = project_court_points(
        calibration["court_points"],
        calibration["H"]
    )

    # ----------------------------------
    # Draw convex hull of calibrated area
    # ----------------------------------

    hull = cv2.convexHull(
        projected.astype(np.float32)
    )

    hull_int = np.round(
        hull
    ).astype(np.int32)

    overlay = output.copy()

    cv2.polylines(
        overlay,
        [hull_int],
        True,
        (0, 255, 0),
        5,
        cv2.LINE_AA
    )

    # Slight transparent fill
    cv2.fillPoly(
        overlay,
        [hull_int],
        (0, 255, 0)
    )

    output = cv2.addWeighted(
        overlay,
        0.15,
        output,
        0.85,
        0
    )

    # Draw outline again so it's easy to see
    cv2.polylines(
        output,
        [hull_int],
        True,
        (0, 255, 0),
        5,
        cv2.LINE_AA
    )

    # ----------------------------------
    # Draw each calibrated landmark
    # ----------------------------------

    for i, point in enumerate(projected):
        x = int(round(point[0]))
        y = int(round(point[1]))

        cv2.circle(
            output,
            (x, y),
            9,
            (0, 0, 255),
            -1
        )

        name = str(
            calibration[
                "landmark_names"
            ][i]
        )

        cv2.putText(
            output,
            str(i + 1),
            (x + 12, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return output


def main(
    video_path,
    calibration_dir,
    output_path,
    max_gap
):
    calibrations = load_calibrations(
        calibration_dir
    )

    if not calibrations:
        raise ValueError(
            "No calibration files found."
        )

    print("Loaded calibration frames:")
    print([
        c["frame"]
        for c in calibrations
    ])

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():
        raise ValueError(
            f"Could not open video: "
            f"{video_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        fps,
        (width, height)
    )

    frame_num = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        calibration = (
            find_nearest_calibration(
                frame_num,
                calibrations
            )
        )

        gap = abs(
            frame_num
            - calibration["frame"]
        )

        if gap <= max_gap:
            output_frame = (
                draw_calibrated_region(
                    frame,
                    calibration
                )
            )

            status = (
                f"Mapped court region "
                f"(calibration frame "
                f"{calibration['frame']}, "
                f"gap {gap})"
            )

        else:
            output_frame = frame.copy()

            status = (
                "No nearby court calibration"
            )

        cv2.rectangle(
            output_frame,
            (20, 20),
            (780, 105),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            output_frame,
            f"Frame: {frame_num}",
            (35, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            output_frame,
            status,
            (35, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        writer.write(
            output_frame
        )

        frame_num += 1

        if frame_num % 50 == 0:
            print(
                f"Processed "
                f"{frame_num}/"
                f"{total_frames}"
            )

    cap.release()
    writer.release()

    print()
    print(
        "Mapped-region video saved to:"
    )
    print(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--calibration_dir",
        required=True
    )

    parser.add_argument(
        "--output_path",
        required=True
    )

    parser.add_argument(
        "--max_gap",
        type=int,
        default=2
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        calibration_dir=args.calibration_dir,
        output_path=args.output_path,
        max_gap=args.max_gap
    )
