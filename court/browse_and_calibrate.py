import argparse
import os

import cv2
import numpy as np


COURT_WIDTH = 10.97
COURT_LENGTH = 23.77
SINGLES_WIDTH = 8.23

SINGLES_LEFT = (COURT_WIDTH - SINGLES_WIDTH) / 2.0
SINGLES_RIGHT = COURT_WIDTH - SINGLES_LEFT

CENTER_X = COURT_WIDTH / 2.0

FAR_SERVICE_Y = COURT_LENGTH / 2.0 - 6.40
NEAR_SERVICE_Y = COURT_LENGTH / 2.0 + 6.40


LANDMARKS = {
    "far_left_doubles_baseline": (0.0, 0.0),
    "far_left_singles_baseline": (SINGLES_LEFT, 0.0),
    "far_center_baseline": (CENTER_X, 0.0),
    "far_right_singles_baseline": (SINGLES_RIGHT, 0.0),
    "far_right_doubles_baseline": (COURT_WIDTH, 0.0),

    "far_left_singles_service": (SINGLES_LEFT, FAR_SERVICE_Y),
    "far_center_service": (CENTER_X, FAR_SERVICE_Y),
    "far_right_singles_service": (SINGLES_RIGHT, FAR_SERVICE_Y),

    "near_left_singles_service": (SINGLES_LEFT, NEAR_SERVICE_Y),
    "near_center_service": (CENTER_X, NEAR_SERVICE_Y),
    "near_right_singles_service": (SINGLES_RIGHT, NEAR_SERVICE_Y),

    "near_left_doubles_baseline": (0.0, COURT_LENGTH),
    "near_left_singles_baseline": (SINGLES_LEFT, COURT_LENGTH),
    "near_center_baseline": (CENTER_X, COURT_LENGTH),
    "near_right_singles_baseline": (SINGLES_RIGHT, COURT_LENGTH),
    "near_right_doubles_baseline": (COURT_WIDTH, COURT_LENGTH),
}


clicked_points = []
current_landmarks = []
calibration_mode = False


def mouse_callback(event, x, y, flags, param):
    global clicked_points
    global calibration_mode

    if not calibration_mode:
        return

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if len(clicked_points) >= len(current_landmarks):
        return

    clicked_points.append((x, y))

    name = current_landmarks[len(clicked_points) - 1]

    print(
        f"{len(clicked_points)}. {name}: "
        f"image=({x}, {y})"
    )


def read_frame(cap, frame_num):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)

    success, frame = cap.read()

    if not success:
        return None

    return frame


def draw_browser_overlay(frame, frame_num, total_frames):
    display = frame.copy()

    cv2.rectangle(
        display,
        (10, 10),
        (850, 115),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        display,
        f"Frame: {frame_num} / {total_frames - 1}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        display,
        "A/D: -1/+1   J/L: -10/+10   C: calibrate   Q: quit",
        (25, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return display


def draw_calibration_overlay(frame):
    display = frame.copy()

    for i, (x, y) in enumerate(clicked_points):
        cv2.circle(
            display,
            (x, y),
            8,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            display,
            str(i + 1),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    if len(clicked_points) < len(current_landmarks):
        next_name = current_landmarks[len(clicked_points)]

        text = (
            f"CLICK {len(clicked_points) + 1}: "
            f"{next_name}"
        )
    else:
        text = "All points selected"

    cv2.rectangle(
        display,
        (10, 10),
        (1100, 115),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        display,
        text,
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        display,
        "U: undo   R: reset   S: save   X: cancel",
        (25, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return display


def choose_landmarks():
    print()
    print("Available landmarks:")
    print()

    names = list(LANDMARKS.keys())

    for i, name in enumerate(names):
        x, y = LANDMARKS[name]

        print(
            f"{i}: {name} "
            f"-> ({x:.3f}, {y:.3f})"
        )

    print()
    print(
        "Enter the landmark numbers you can see, "
        "in the order you want to click them."
    )

    print(
        "Example: 8 10 14 12"
    )

    raw = input("> ").strip()

    indexes = [
        int(value)
        for value in raw.split()
    ]

    if len(indexes) < 4:
        raise ValueError(
            "You need at least 4 landmarks."
        )

    selected = []

    for index in indexes:
        if index < 0 or index >= len(names):
            raise ValueError(
                f"Invalid landmark number: {index}"
            )

        selected.append(names[index])

    return selected


def save_calibration(
    frame_num,
    output_dir
):
    image_points = np.array(
        clicked_points,
        dtype=np.float32
    )

    court_points = np.array(
        [
            LANDMARKS[name]
            for name in current_landmarks
        ],
        dtype=np.float32
    )

    H, mask = cv2.findHomography(
        image_points,
        court_points,
        cv2.RANSAC,
        5.0
    )

    if H is None:
        print("Could not calculate homography.")
        return False

    projected = cv2.perspectiveTransform(
        image_points.reshape(-1, 1, 2),
        H
    ).reshape(-1, 2)

    errors = np.linalg.norm(
        projected - court_points,
        axis=1
    )

    mean_error = float(
        np.mean(errors)
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    output_path = os.path.join(
        output_dir,
        f"frame_{frame_num}.npz"
    )

    np.savez(
        output_path,
        homography=H,
        frame=np.array(
            [frame_num],
            dtype=np.int32
        ),
        image_points=image_points,
        court_points=court_points,
        landmark_names=np.array(
            current_landmarks
        ),
        reprojection_errors=errors,
        mean_error=np.array(
            [mean_error],
            dtype=np.float32
        )
    )

    print()
    print(
        f"Saved: {output_path}"
    )

    print(
        f"Mean landmark error: "
        f"{mean_error:.4f} m"
    )

    print()

    for name, error in zip(
        current_landmarks,
        errors
    ):
        print(
            f"{name}: "
            f"{error:.4f} m"
        )

    return True


def main(
    video_path,
    output_dir
):
    global clicked_points
    global current_landmarks
    global calibration_mode

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():
        raise ValueError(
            f"Could not open video: {video_path}"
        )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    frame_num = 0

    window_name = (
        "Browse and Calibrate Court"
    )

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.setMouseCallback(
        window_name,
        mouse_callback
    )

    print()
    print("BROWSE MODE")
    print()
    print("A = previous frame")
    print("D = next frame")
    print("J = back 10 frames")
    print("L = forward 10 frames")
    print("C = calibrate current frame")
    print("Q = quit")
    print()

    while True:
        frame = read_frame(
            cap,
            frame_num
        )

        if frame is None:
            break

        if calibration_mode:
            display = (
                draw_calibration_overlay(
                    frame
                )
            )
        else:
            display = (
                draw_browser_overlay(
                    frame,
                    frame_num,
                    total_frames
                )
            )

        cv2.imshow(
            window_name,
            display
        )

        key = (
            cv2.waitKey(0)
            & 0xFF
        )

        # -----------------------
        # Calibration mode
        # -----------------------

        if calibration_mode:

            if key == ord("u"):
                if clicked_points:
                    clicked_points.pop()

            elif key == ord("r"):
                clicked_points = []

            elif key == ord("x"):
                print(
                    "Calibration cancelled."
                )

                clicked_points = []
                current_landmarks = []
                calibration_mode = False

            elif key == ord("s"):

                if (
                    len(clicked_points)
                    != len(current_landmarks)
                ):
                    print(
                        "Click all selected "
                        "landmarks first."
                    )

                    continue

                saved = save_calibration(
                    frame_num,
                    output_dir
                )

                if saved:
                    clicked_points = []
                    current_landmarks = []
                    calibration_mode = False

            continue

        # -----------------------
        # Browse mode
        # -----------------------

        if key == ord("q"):
            break

        elif key == ord("a"):
            frame_num = max(
                0,
                frame_num - 1
            )

        elif key == ord("d"):
            frame_num = min(
                total_frames - 1,
                frame_num + 1
            )

        elif key == ord("j"):
            frame_num = max(
                0,
                frame_num - 10
            )

        elif key == ord("l"):
            frame_num = min(
                total_frames - 1,
                frame_num + 10
            )

        elif key == ord("c"):
            print()
            print(
                f"Calibrating frame "
                f"{frame_num}"
            )

            try:
                current_landmarks = (
                    choose_landmarks()
                )
            except ValueError as e:
                print(e)
                continue

            clicked_points = []
            calibration_mode = True

            print()
            print(
                "Click these in order:"
            )

            for i, name in enumerate(
                current_landmarks
            ):
                print(
                    f"{i + 1}. {name}"
                )

            print()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Browse a moving tennis video "
            "and manually calibrate useful "
            "court keyframes."
        )
    )

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--output_dir",
        default=(
            "output-videos/"
            "courtside_calibrations"
        )
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        output_dir=args.output_dir
    )
