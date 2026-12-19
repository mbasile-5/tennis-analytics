import argparse
from pathlib import Path

import cv2
import numpy as np


def detect_court_lines(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Identify the blue playing surface

    blue_mask = cv2.inRange(
        hsv,
        np.array([90, 45, 35]),
        np.array([145, 255, 255])
    )

    # Include white markings adjacent to
    # the blue playing surface
    # Connect nearby blue court regions
    kernel_close = np.ones((15, 15), np.uint8)

    blue_mask = cv2.morphologyEx(
        blue_mask,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    # Keep the largest connected blue region
    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            blue_mask,
            connectivity=8
        )
    )

    if num_labels > 1:

        largest = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        blue_mask = (
            (labels == largest).astype(np.uint8) * 255
        )


    kernel = np.ones((25, 25), np.uint8)

    court_region = cv2.dilate(
        blue_mask,
        kernel,
        iterations=1
    )

    # Identify white court markings

    white_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 165]),
        np.array([180, 85, 255])
    )

    mask = cv2.bitwise_and(
        white_mask,
        court_region
    )

    edges = cv2.Canny(mask, 50, 150)

    # Extract long straight line segments

    detected = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=150,
        maxLineGap=15
    )

    lines = []

    if detected is not None:

        for line in detected:

            x1, y1, x2, y2 = line.reshape(-1)

            length = np.hypot(
                x2 - x1,
                y2 - y1
            )

            angle = np.degrees(
                np.arctan2(
                    y2 - y1,
                    x2 - x1
                )
            ) % 180

            lines.append({
                "start": np.array([x1, y1]),
                "end": np.array([x2, y2]),
                "length": float(length),
                "angle": float(angle)
            })

    lines.sort(
        key=lambda line: line["length"],
        reverse=True
    )

    return lines, mask


def main(args):

    image = cv2.imread(args.image)

    if image is None:
        raise ValueError("Could not read image.")

    lines, mask = detect_court_lines(image)

    output = image.copy()

    print(f"\nDetected segments: {len(lines)}\n")

    for i, line in enumerate(lines):

        start = tuple(line["start"].astype(int))
        end = tuple(line["end"].astype(int))

        cv2.line(
            output,
            start,
            end,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )

        midpoint = tuple(
            ((line["start"] + line["end"]) / 2)
            .astype(int)
        )

        cv2.putText(
            output,
            f"{i}",
            midpoint,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        print(
            f"Line {i:2d}: "
            f"length={line['length']:7.1f}px "
            f"angle={line['angle']:6.1f} degrees"
        )

    directory = Path("output-videos")
    directory.mkdir(exist_ok=True)

    cv2.imwrite(
        str(directory / "detected_court_lines.jpg"),
        output
    )

    cv2.imwrite(
        str(directory / "court_line_mask.jpg"),
        mask
    )

    scale = min(1.0, 1400 / image.shape[1])

    display = cv2.resize(
        output,
        None,
        fx=scale,
        fy=scale
    )

    cv2.imshow("Detected Court Lines", display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="dataset/court_pose/images/val/frame_0065.jpg"
    )

    main(parser.parse_args())
