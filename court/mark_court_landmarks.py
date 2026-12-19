import argparse
import cv2
import numpy as np
import os


# -----------------------------------------
# Regulation tennis court dimensions
# All coordinates are in meters.
#
# Coordinate system:
#
#        FAR BASELINE
# y=0
#
#        FAR SERVICE LINE
# y=5.485
#
#        NET
# y=11.885
#
#        NEAR SERVICE LINE
# y=18.285
#
#        NEAR BASELINE
# y=23.77
#
#
# x=0 ------------------------ x=10.97
#       full doubles width
# -----------------------------------------

COURT_WIDTH = 10.97
COURT_LENGTH = 23.77
SINGLES_WIDTH = 8.23

SINGLES_LEFT = (COURT_WIDTH - SINGLES_WIDTH) / 2.0
SINGLES_RIGHT = COURT_WIDTH - SINGLES_LEFT

CENTER_X = COURT_WIDTH / 2.0

FAR_SERVICE_Y = COURT_LENGTH / 2.0 - 6.40
NEAR_SERVICE_Y = COURT_LENGTH / 2.0 + 6.40


LANDMARKS = {

    # -------------------------
    # Far baseline
    # -------------------------

    "far_left_doubles_baseline":
        (0.0, 0.0),

    "far_left_singles_baseline":
        (SINGLES_LEFT, 0.0),

    "far_center_baseline":
        (CENTER_X, 0.0),

    "far_right_singles_baseline":
        (SINGLES_RIGHT, 0.0),

    "far_right_doubles_baseline":
        (COURT_WIDTH, 0.0),

    # -------------------------
    # Far service line
    # -------------------------

    "far_left_singles_service":
        (SINGLES_LEFT, FAR_SERVICE_Y),

    "far_center_service":
        (CENTER_X, FAR_SERVICE_Y),

    "far_right_singles_service":
        (SINGLES_RIGHT, FAR_SERVICE_Y),

    # -------------------------
    # Near service line
    # -------------------------

    "near_left_singles_service":
        (SINGLES_LEFT, NEAR_SERVICE_Y),

    "near_center_service":
        (CENTER_X, NEAR_SERVICE_Y),

    "near_right_singles_service":
        (SINGLES_RIGHT, NEAR_SERVICE_Y),

    # -------------------------
    # Near baseline
    # -------------------------

    "near_left_doubles_baseline":
        (0.0, COURT_LENGTH),

    "near_left_singles_baseline":
        (SINGLES_LEFT, COURT_LENGTH),

    "near_center_baseline":
        (CENTER_X, COURT_LENGTH),

    "near_right_singles_baseline":
        (SINGLES_RIGHT, COURT_LENGTH),

    "near_right_doubles_baseline":
        (COURT_WIDTH, COURT_LENGTH),
}


clicked_points = []


def mouse_callback(event, x, y, flags, param):
    global clicked_points

    landmarks = param

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if len(clicked_points) >= len(landmarks):
        return

    clicked_points.append((x, y))

    landmark_name = landmarks[len(clicked_points) - 1]

    print(
        f"{landmark_name}: "
        f"image=({x}, {y})"
    )


def draw_points(frame, landmarks):
    display = frame.copy()

    for i, (x, y) in enumerate(clicked_points):
        name = landmarks[i]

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

    current = len(clicked_points)

    if current < len(landmarks):
        text = (
            f"CLICK {current + 1}: "
            f"{landmarks[current]}"
        )
    else:
        text = "All points selected - press S to save"

    cv2.rectangle(
        display,
        (10, 10),
        (1000, 65),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        display,
        text,
        (25, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return display


def main(
    video_path,
    frame_num,
    landmark_names,
    output_path
):
    global clicked_points

    # Make sure all landmark names are valid
    for name in landmark_names:
        if name not in LANDMARKS:
            print(f"\nUnknown landmark: {name}")
            print("\nAvailable landmarks:")

            for key in LANDMARKS:
                print(f"  {key}")

            raise ValueError(
                f"Invalid landmark name: {name}"
            )

    if len(landmark_names) < 4:
        raise ValueError(
            "At least 4 landmarks are required."
        )

    cap = cv2.VideoCapture(video_path)

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_num
    )

    success, frame = cap.read()

    cap.release()

    if not success:
        raise ValueError(
            f"Could not read frame {frame_num}"
        )

    clicked_points = []

    print()
    print(f"Video: {video_path}")
    print(f"Frame: {frame_num}")
    print()
    print("Click the following points IN THIS ORDER:")
    print()

    for i, name in enumerate(landmark_names):
        court_x, court_y = LANDMARKS[name]

        print(
            f"{i + 1}. {name} "
            f"-> court ({court_x:.3f}, {court_y:.3f})"
        )

    print()
    print("Controls:")
    print("  Left click = select point")
    print("  U = undo last point")
    print("  R = reset all points")
    print("  S = save calibration")
    print("  Q = quit without saving")
    print()

    window_name = "Court Landmark Calibration"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.setMouseCallback(
        window_name,
        mouse_callback,
        landmark_names
    )

    while True:
        display = draw_points(
            frame,
            landmark_names
        )

        cv2.imshow(
            window_name,
            display
        )

        key = cv2.waitKey(20) & 0xFF

        if key == ord("u"):

            if clicked_points:
                removed = clicked_points.pop()

                print(
                    f"Removed point: {removed}"
                )

        elif key == ord("r"):

            clicked_points = []

            print("Reset all points.")

        elif key == ord("q"):

            print("Calibration cancelled.")

            cv2.destroyAllWindows()
            return

        elif key == ord("s"):

            if len(clicked_points) != len(
                landmark_names
            ):
                print(
                    "You must click every requested "
                    "landmark before saving."
                )

                continue

            break

    cv2.destroyAllWindows()

    # ------------------------------------
    # Build image point array
    # ------------------------------------

    image_points = np.array(
        clicked_points,
        dtype=np.float32
    )

    # ------------------------------------
    # Build matching real-court points
    # ------------------------------------

    court_points = np.array(
        [
            LANDMARKS[name]
            for name in landmark_names
        ],
        dtype=np.float32
    )

    # ------------------------------------
    # IMAGE -> COURT homography
    # ------------------------------------

    H, mask = cv2.findHomography(
        image_points,
        court_points,
        cv2.RANSAC,
        5.0
    )

    if H is None:
        raise ValueError(
            "Homography could not be calculated."
        )

    # ------------------------------------
    # Test reprojection accuracy
    # ------------------------------------

    projected = cv2.perspectiveTransform(
        image_points.reshape(-1, 1, 2),
        H
    ).reshape(-1, 2)

    errors = np.linalg.norm(
        projected - court_points,
        axis=1
    )

    mean_error = float(np.mean(errors))

    print()
    print("Calibration results:")
    print()

    for i, name in enumerate(landmark_names):
        print(
            f"{name}: "
            f"error={errors[i]:.4f} m"
        )

    print()
    print(
        f"Mean calibration error: "
        f"{mean_error:.4f} m"
    )

    # Create destination directory if needed
    directory = os.path.dirname(output_path)

    if directory:
        os.makedirs(
            directory,
            exist_ok=True
        )

    # ------------------------------------
    # Save everything
    # ------------------------------------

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
            landmark_names
        )
    )

    print()
    print(
        f"Saved calibration to: "
        f"{output_path}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Manually mark visible tennis court "
            "landmarks on one video frame."
        )
    )

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--frame",
        required=True,
        type=int
    )

    parser.add_argument(
        "--landmarks",
        nargs="+",
        required=True,
        help=(
            "Court landmarks to click in order. "
            "At least four are required."
        )
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        frame_num=args.frame,
        landmark_names=args.landmarks,
        output_path=args.output
    )
