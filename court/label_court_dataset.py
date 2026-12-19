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

NET_Y = COURT_LENGTH / 2.0
FAR_SERVICE_Y = NET_Y - 6.40
NEAR_SERVICE_Y = NET_Y + 6.40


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
selected_landmarks = []
label_mode = False


def mouse_callback(event, x, y, flags, param):
    global clicked_points
    global label_mode

    if not label_mode:
        return

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if len(clicked_points) >= len(selected_landmarks):
        return

    clicked_points.append((x, y))

    name = selected_landmarks[len(clicked_points) - 1]

    print(
        f"{len(clicked_points)}. {name}: ({x}, {y})"
    )


def get_images(images_dir):
    filenames = []

    for filename in os.listdir(images_dir):
        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            filenames.append(filename)

    filenames.sort()

    return filenames


def draw_browse_overlay(
    image,
    filename,
    index,
    total
):
    display = image.copy()

    cv2.rectangle(
        display,
        (10, 10),
        (1000, 120),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        display,
        f"{filename}   ({index + 1}/{total})",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        display,
        "A/D: prev/next   L: label   K: skip   Q: quit",
        (25, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return display


def draw_label_overlay(image):
    display = image.copy()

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

    if len(clicked_points) < len(selected_landmarks):
        next_name = selected_landmarks[
            len(clicked_points)
        ]

        status = (
            f"CLICK {len(clicked_points) + 1}: "
            f"{next_name}"
        )
    else:
        status = "All selected points clicked"

    cv2.rectangle(
        display,
        (10, 10),
        (1150, 120),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        display,
        status,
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
    names = list(LANDMARKS.keys())

    print()
    print("Available landmarks:")
    print()

    for i, name in enumerate(names):
        x, y = LANDMARKS[name]

        print(
            f"{i}: {name} "
            f"-> ({x:.3f}, {y:.3f})"
        )

    print()
    print(
        "Enter the landmark numbers visible "
        "in this image, in click order."
    )

    print("Example: 8 10 14 12")

    raw = input("> ").strip()

    indexes = [
        int(value)
        for value in raw.split()
    ]

    if len(indexes) < 4:
        raise ValueError(
            "Use at least 4 visible landmarks."
        )

    selected = []

    for index in indexes:
        if index < 0 or index >= len(names):
            raise ValueError(
                f"Invalid landmark number: {index}"
            )

        selected.append(
            names[index]
        )

    return selected


def save_label(
    filename,
    labels_dir
):
    os.makedirs(
        labels_dir,
        exist_ok=True
    )

    stem = os.path.splitext(
        filename
    )[0]

    output_path = os.path.join(
        labels_dir,
        f"{stem}.npz"
    )

    image_points = np.array(
        clicked_points,
        dtype=np.float32
    )

    court_points = np.array(
        [
            LANDMARKS[name]
            for name in selected_landmarks
        ],
        dtype=np.float32
    )

    np.savez(
        output_path,
        image_points=image_points,
        court_points=court_points,
        landmark_names=np.array(
            selected_landmarks
        )
    )

    print()
    print(
        f"Saved label: {output_path}"
    )

    return output_path


def label_exists(
    filename,
    labels_dir
):
    stem = os.path.splitext(
        filename
    )[0]

    path = os.path.join(
        labels_dir,
        f"{stem}.npz"
    )

    return os.path.exists(path)


def main(
    images_dir,
    labels_dir
):
    global clicked_points
    global selected_landmarks
    global label_mode

    images = get_images(
        images_dir
    )

    if not images:
        raise ValueError(
            f"No images found in {images_dir}"
        )

    index = 0

    window_name = "Court Dataset Labeler"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.setMouseCallback(
        window_name,
        mouse_callback
    )

    print()
    print("DATASET LABELER")
    print()
    print("A = previous image")
    print("D = next image")
    print("L = label current image")
    print("K = skip current image")
    print("Q = quit")
    print()

    while True:
        filename = images[index]

        image_path = os.path.join(
            images_dir,
            filename
        )

        image = cv2.imread(
            image_path
        )

        if image is None:
            print(
                f"Could not read {image_path}"
            )

            index = min(
                len(images) - 1,
                index + 1
            )

            continue

        if label_mode:
            display = draw_label_overlay(
                image
            )
        else:
            display = draw_browse_overlay(
                image,
                filename,
                index,
                len(images)
            )

            if label_exists(
                filename,
                labels_dir
            ):
                cv2.putText(
                    display,
                    "ALREADY LABELED",
                    (25, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

        cv2.imshow(
            window_name,
            display
        )

        key = cv2.waitKey(0) & 0xFF

        if label_mode:
            if key == ord("u"):
                if clicked_points:
                    clicked_points.pop()

            elif key == ord("r"):
                clicked_points = []

            elif key == ord("x"):
                clicked_points = []
                selected_landmarks = []
                label_mode = False

                print(
                    "Labeling cancelled."
                )

            elif key == ord("s"):
                if (
                    len(clicked_points)
                    != len(selected_landmarks)
                ):
                    print(
                        "Click all selected "
                        "landmarks before saving."
                    )

                    continue

                save_label(
                    filename,
                    labels_dir
                )

                clicked_points = []
                selected_landmarks = []
                label_mode = False

                if index < len(images) - 1:
                    index += 1

            continue

        if key == ord("q"):
            break

        elif key == ord("a"):
            index = max(
                0,
                index - 1
            )

        elif key == ord("d"):
            index = min(
                len(images) - 1,
                index + 1
            )

        elif key == ord("k"):
            if index < len(images) - 1:
                index += 1

        elif key == ord("l"):
            print()
            print(
                f"Labeling: {filename}"
            )

            try:
                selected_landmarks = (
                    choose_landmarks()
                )
            except ValueError as e:
                print(e)
                continue

            clicked_points = []
            label_mode = True

            print()
            print(
                "Click these landmarks "
                "in this order:"
            )

            for i, name in enumerate(
                selected_landmarks
            ):
                print(
                    f"{i + 1}. {name}"
                )

            print()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Label extracted tennis court "
            "images with visible court landmarks."
        )
    )

    parser.add_argument(
        "--images_dir",
        default=(
            "dataset/court_landmarks/images"
        )
    )

    parser.add_argument(
        "--labels_dir",
        default=(
            "dataset/court_landmarks/labels"
        )
    )

    args = parser.parse_args()

    main(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir
    )
