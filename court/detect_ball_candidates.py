import argparse
import cv2
import numpy as np

from refine_ball_trajectory import load_positions


def detect_ball_candidates(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Identify yellow-green pixels
    lower = np.array([20, 65, 100])
    upper = np.array([85, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    # Connect nearby pixels belonging to
    # the same ball or motion-blurred ball

    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        # Reject extremely small noise and
        # large objects such as clothing

        if area < 3 or area > 1000:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w < 2 or h < 2:
            continue

        if w > 70 or h > 70:
            continue

        aspect = max(w, h) / min(w, h)

        # Allow elongated shapes due to motion blur

        if aspect > 6:
            continue

        moments = cv2.moments(contour)

        if moments["m00"] == 0:
            continue

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        candidates.append({
            "point": np.array([cx, cy]),
            "area": area,
            "bbox": (x, y, w, h)
        })

    return candidates, mask


def main(args):

    positions = load_positions(args.csv)

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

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

    color_frames = 0
    tracknet_frames = 0
    agreement_frames = 0
    color_only_frames = 0

    while True:

        success, image = cap.read()

        if not success:
            break

        candidates, mask = detect_ball_candidates(image)

        tracknet = positions.get(frame_num)

        if candidates:
            color_frames += 1

        if tracknet is not None:
            tracknet_frames += 1

        if candidates and tracknet is None:
            color_only_frames += 1

        agreement = False

        # Draw all color-based ball candidates

        for candidate in candidates:

            cx, cy = candidate["point"]

            color = (0, 165, 255)

            # Check agreement with TrackNet

            if tracknet is not None:

                distance = np.linalg.norm(
                    candidate["point"] - tracknet
                )

                if distance < 25:

                    color = (0, 255, 0)
                    agreement = True

            cv2.circle(
                image,
                (int(cx), int(cy)),
                12,
                color,
                2
            )

        if agreement:
            agreement_frames += 1

        # Draw original TrackNet detection

        if tracknet is not None:

            cv2.circle(
                image,
                tuple(tracknet.astype(int)),
                20,
                (255, 255, 0),
                3
            )

        # Diagnostic information

        cv2.rectangle(
            image,
            (0, 0),
            (min(width, 1200), 115),
            (0, 0, 0),
            -1
        )

        status = (
            f"Frame {frame_num} | "
            f"Color candidates: {len(candidates)} | "
            f"TrackNet: {'YES' if tracknet is not None else 'NO'}"
        )

        cv2.putText(
            image,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2
        )

        cv2.putText(
            image,
            "Orange: color | Cyan: TrackNet | Green: agreement",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        writer.write(image)

        frame_num += 1

    cap.release()
    writer.release()

    print("\nBALL CANDIDATE RESULTS")

    print(f"Total frames: {frame_num}")
    print(f"TrackNet frames: {tracknet_frames}")
    print(f"Color candidate frames: {color_frames}")
    print(f"Agreement frames: {agreement_frames}")
    print(f"Color-only candidate frames: {color_only_frames}")

    if frame_num:
        print(
            f"Color candidate coverage: "
            f"{100 * color_frames / frame_num:.1f}%"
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
        default="output-videos/courtside_1_ball_candidates.mp4"
    )

    main(parser.parse_args())
