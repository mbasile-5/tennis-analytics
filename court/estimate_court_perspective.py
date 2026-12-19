import argparse

import cv2
import numpy as np
from ultralytics import YOLO

from detect_court_lines import detect_court_lines

from visibility_court_mapper import map_court


MODEL_PATH = "runs/court_pose/first_model/weights/best.pt"


# Calculate the angle between two directions.
# Opposite directions represent the same line.

def angle_difference(a, b):

    a = a / max(np.linalg.norm(a), 1e-9)
    b = b / max(np.linalg.norm(b), 1e-9)

    cosine = np.clip(
        abs(np.dot(a, b)),
        0,
        1
    )

    return np.degrees(np.arccos(cosine))


# Direction from an image point toward
# a homogeneous vanishing point.

def direction_to_vp(point, vp):

    return vp[:2] - point * vp[2]


# Assign detected segments to one of the
# two court direction families.

def group_lines(lines, H, threshold=15):

    # The first two homography columns
    # represent the two vanishing points.

    vp_width = H[:, 0]
    vp_length = H[:, 1]

    width_lines = []
    length_lines = []

    for line in lines:

        start = line["start"].astype(float)
        end = line["end"].astype(float)

        midpoint = (start + end) / 2

        direction = end - start

        width_direction = direction_to_vp(
            midpoint,
            vp_width
        )

        length_direction = direction_to_vp(
            midpoint,
            vp_length
        )

        width_error = angle_difference(
            direction,
            width_direction
        )

        length_error = angle_difference(
            direction,
            length_direction
        )

        if min(width_error, length_error) > threshold:
            continue

        if abs(width_error - length_error) < 5:
            continue

        if width_error < length_error:

            width_lines.append(line)

        else:

            length_lines.append(line)

    return width_lines, length_lines


# Robust vanishing point estimation using
# pairs of detected line segments.

def estimate_vanishing_point(lines, threshold=3):

    if len(lines) < 2:
        return None, []

    equations = []

    for line in lines:

        a = np.append(line["start"], 1)
        b = np.append(line["end"], 1)

        equation = np.cross(a, b).astype(float)

        equation /= max(
            np.linalg.norm(equation[:2]),
            1e-9
        )

        equations.append(equation)

    best_score = -1
    best_vp = None
    best_inliers = []

    for i in range(len(lines)):

        for j in range(i + 1, len(lines)):

            # Avoid using two nearly coincident
            # detections of the same marking.

            midpoint_j = (
                lines[j]["start"]
                + lines[j]["end"]
            ) / 2

            separation = abs(
                np.dot(
                    equations[i],
                    np.append(midpoint_j, 1)
                )
            )

            if separation < 20:
                continue

            vp = np.cross(
                equations[i],
                equations[j]
            )

            norm = np.linalg.norm(vp)

            if norm < 1e-9:
                continue

            vp = vp / norm

            inliers = []
            score = 0

            for k, line in enumerate(lines):

                midpoint = (
                    line["start"]
                    + line["end"]
                ) / 2

                direction = (
                    line["end"]
                    - line["start"]
                )

                expected = direction_to_vp(
                    midpoint,
                    vp
                )

                error = angle_difference(
                    direction,
                    expected
                )

                if error <= threshold:

                    inliers.append(k)

                    score += line["length"]

            if score > best_score:

                best_score = score
                best_vp = vp
                best_inliers = inliers

    if best_vp is None or len(best_inliers) < 2:
        return None, []

    return best_vp, [
        lines[i] for i in best_inliers
    ]


def draw_lines(image, lines, color):

    for line in lines:

        start = tuple(line["start"].astype(int))
        end = tuple(line["end"].astype(int))

        cv2.line(
            image,
            start,
            end,
            color,
            4,
            cv2.LINE_AA
        )


def print_vp(name, vp):

    if vp is None:

        print(f"{name}: unavailable")

    elif abs(vp[2]) < 1e-9:

        print(f"{name}: at infinity")

    else:

        point = vp[:2] / vp[2]

        print(
            f"{name}: "
            f"({point[0]:.1f}, {point[1]:.1f})"
        )


def main(args):

    image = cv2.imread(args.image)

    if image is None:
        raise ValueError("Could not read image.")

    model = YOLO(args.model)

    solution, _ = map_court(
        model,
        image
    )

    if solution is None:

        print("No initial court mapping available.")
        return

    H = solution["H"]

    lines, mask = detect_court_lines(image)

    width_lines, length_lines = group_lines(
        lines,
        H,
        threshold=args.angle
    )

    vp_width, width_inliers = (
        estimate_vanishing_point(width_lines)
    )

    vp_length, length_inliers = (
        estimate_vanishing_point(length_lines)
    )

    print("\nPERSPECTIVE ESTIMATION")

    print(f"Detected segments: {len(lines)}")
    print(f"Width candidates: {len(width_lines)}")
    print(f"Length candidates: {len(length_lines)}")

    print(f"Width inliers: {len(width_inliers)}")
    print(f"Length inliers: {len(length_inliers)}")

    print_vp("Width vanishing point", vp_width)
    print_vp("Length vanishing point", vp_length)

    output = image.copy()

    # Green: baselines and service lines
    draw_lines(
        output,
        width_inliers,
        (0, 255, 0)
    )

    # Orange: sidelines and center service line
    draw_lines(
        output,
        length_inliers,
        (0, 165, 255)
    )

    cv2.rectangle(
        output,
        (0, 0),
        (min(image.shape[1], 950), 100),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        "Green: baselines / service lines",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        "Orange: sidelines / center service",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 165, 255),
        2
    )

    cv2.imwrite(
        "output-videos/court_perspective.jpg",
        output
    )

    scale = min(
        1.0,
        1400 / image.shape[1]
    )

    display = cv2.resize(
        output,
        None,
        fx=scale,
        fy=scale
    )

    cv2.imshow("Court Perspective", display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="dataset/court_pose/images/val/frame_0065.jpg"
    )

    parser.add_argument(
        "--model",
        default=MODEL_PATH
    )

    parser.add_argument(
        "--angle",
        type=float,
        default=15
    )

    main(parser.parse_args())
