import argparse
import os
import random
import shutil

import cv2
import numpy as np
import yaml


# IMPORTANT:
# This order MUST match the landmark names used by label_court_dataset.py.
KEYPOINT_NAMES = [
    "far_left_doubles_baseline",
    "far_left_singles_baseline",
    "far_center_baseline",
    "far_right_singles_baseline",
    "far_right_doubles_baseline",

    "far_left_singles_service",
    "far_center_service",
    "far_right_singles_service",

    "near_left_singles_service",
    "near_center_service",
    "near_right_singles_service",

    "near_left_doubles_baseline",
    "near_left_singles_baseline",
    "near_center_baseline",
    "near_right_singles_baseline",
    "near_right_doubles_baseline",
]


def find_image(images_dir, stem):
    extensions = [".jpg", ".jpeg", ".png"]

    for extension in extensions:
        path = os.path.join(
            images_dir,
            stem + extension
        )

        if os.path.exists(path):
            return path

    return None


def convert_label(
    image_path,
    npz_path,
    output_label_path
):
    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not read image: {image_path}")
        return False

    height, width = image.shape[:2]

    data = np.load(
        npz_path,
        allow_pickle=True
    )

    landmark_names = [
        str(name)
        for name in data["landmark_names"]
    ]

    image_points = data["image_points"]

    # -------------------------------------
    # Build all 16 keypoints.
    #
    # Missing point:
    #     0 0 0
    #
    # Visible labeled point:
    #     normalized_x normalized_y 2
    # -------------------------------------

    keypoints = []

    visible_x = []
    visible_y = []

    point_lookup = {}

    for name, point in zip(
        landmark_names,
        image_points
    ):
        point_lookup[name] = point

    for name in KEYPOINT_NAMES:

        if name in point_lookup:
            x, y = point_lookup[name]

            x = float(x)
            y = float(y)

            # Normalize to 0-1
            x_norm = x / width
            y_norm = y / height

            # Clamp in case a click is right on edge
            x_norm = min(max(x_norm, 0.0), 1.0)
            y_norm = min(max(y_norm, 0.0), 1.0)

            keypoints.extend([
                x_norm,
                y_norm,
                2
            ])

            visible_x.append(x)
            visible_y.append(y)

        else:
            keypoints.extend([
                0.0,
                0.0,
                0
            ])

    if len(visible_x) < 4:
        print(
            f"Skipping {npz_path}: "
            f"fewer than 4 visible keypoints"
        )
        return False

    # -------------------------------------
    # Build bounding box around the visible
    # court landmarks.
    #
    # YOLO Pose requires an object box.
    # Here the "object" is the visible court
    # region represented by our keypoints.
    # -------------------------------------

    x_min = min(visible_x)
    x_max = max(visible_x)

    y_min = min(visible_y)
    y_max = max(visible_y)

    box_width = x_max - x_min
    box_height = y_max - y_min

    # Add padding around labeled landmarks
    pad_x = max(box_width * 0.10, 10)
    pad_y = max(box_height * 0.10, 10)

    x_min = max(0, x_min - pad_x)
    x_max = min(width, x_max + pad_x)

    y_min = max(0, y_min - pad_y)
    y_max = min(height, y_max + pad_y)

    box_width = x_max - x_min
    box_height = y_max - y_min

    center_x = (
        x_min + x_max
    ) / 2.0

    center_y = (
        y_min + y_max
    ) / 2.0

    # Normalize bounding box
    center_x /= width
    center_y /= height
    box_width /= width
    box_height /= height

    # Class 0 = tennis_court
    values = [
        0,
        center_x,
        center_y,
        box_width,
        box_height,
    ]

    values.extend(keypoints)

    with open(
        output_label_path,
        "w"
    ) as f:
        f.write(
            " ".join(
                str(value)
                for value in values
            )
        )

        f.write("\n")

    return True


def main(
    images_dir,
    labels_dir,
    output_dir,
    val_ratio,
    seed
):
    random.seed(seed)

    label_files = [
        filename
        for filename in os.listdir(labels_dir)
        if filename.endswith(".npz")
    ]

    label_files.sort()

    examples = []

    # -------------------------------------
    # Match every .npz with its image
    # -------------------------------------

    for label_file in label_files:

        stem = os.path.splitext(
            label_file
        )[0]

        image_path = find_image(
            images_dir,
            stem
        )

        if image_path is None:
            print(
                f"No image found for "
                f"{label_file}"
            )

            continue

        examples.append({
            "stem": stem,
            "image": image_path,
            "label": os.path.join(
                labels_dir,
                label_file
            )
        })

    if len(examples) < 2:
        raise ValueError(
            "Not enough labeled examples."
        )

    print(
        f"Found {len(examples)} "
        f"labeled images."
    )

    # -------------------------------------
    # Shuffle and split
    # -------------------------------------

    random.shuffle(examples)

    val_count = max(
        1,
        int(
            len(examples)
            * val_ratio
        )
    )

    val_examples = examples[
        :val_count
    ]

    train_examples = examples[
        val_count:
    ]

    print(
        f"Train: {len(train_examples)}"
    )

    print(
        f"Validation: {len(val_examples)}"
    )

    # -------------------------------------
    # Create output directories
    # -------------------------------------

    for split in [
        "train",
        "val"
    ]:
        os.makedirs(
            os.path.join(
                output_dir,
                "images",
                split
            ),
            exist_ok=True
        )

        os.makedirs(
            os.path.join(
                output_dir,
                "labels",
                split
            ),
            exist_ok=True
        )

    # -------------------------------------
    # Process split
    # -------------------------------------

    for split_name, split_examples in [
        ("train", train_examples),
        ("val", val_examples)
    ]:

        for example in split_examples:

            image_extension = os.path.splitext(
                example["image"]
            )[1]

            destination_image = os.path.join(
                output_dir,
                "images",
                split_name,
                example["stem"]
                + image_extension
            )

            destination_label = os.path.join(
                output_dir,
                "labels",
                split_name,
                example["stem"]
                + ".txt"
            )

            shutil.copy2(
                example["image"],
                destination_image
            )

            success = convert_label(
                example["image"],
                example["label"],
                destination_label
            )

            if not success:
                if os.path.exists(
                    destination_image
                ):
                    os.remove(
                        destination_image
                    )

                if os.path.exists(
                    destination_label
                ):
                    os.remove(
                        destination_label
                    )

    # -------------------------------------
    # Create YAML
    # -------------------------------------

    absolute_output = os.path.abspath(
        output_dir
    )

    yaml_data = {
        "path": absolute_output,

        "train": "images/train",
        "val": "images/val",

        # 16 landmarks,
        # each has x, y, visibility
        "kpt_shape": [
            len(KEYPOINT_NAMES),
            3
        ],

        "names": {
            0: "tennis_court"
        },

        "kpt_names": {
            0: KEYPOINT_NAMES
        }
    }

    yaml_path = os.path.join(
        output_dir,
        "court_pose.yaml"
    )

    with open(
        yaml_path,
        "w"
    ) as f:
        yaml.safe_dump(
            yaml_data,
            f,
            sort_keys=False
        )

    print()
    print("Dataset created.")
    print()
    print(f"Dataset: {absolute_output}")
    print(f"YAML: {yaml_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images_dir",
        default=(
            "dataset/"
            "court_landmarks/"
            "images"
        )
    )

    parser.add_argument(
        "--labels_dir",
        default=(
            "dataset/"
            "court_landmarks/"
            "labels"
        )
    )

    parser.add_argument(
        "--output_dir",
        default=(
            "dataset/"
            "court_pose"
        )
    )

    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    main(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed
    )
