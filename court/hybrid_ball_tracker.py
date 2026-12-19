import csv

import cv2
import numpy as np

from detect_ball_candidates import detect_ball_candidates
from refine_ball_trajectory import load_positions


VIDEO = "dataset/videos/courtside_1.mov"

TRACKNET = "output-videos/courtside_1_ball_coordinates.csv"

OUTPUT = "output-videos/courtside_1_hybrid_ball.mp4"

OUTPUT_CSV = "output-videos/courtside_1_hybrid_ball.csv"


# Estimate camera movement between frames.

def camera_motion(previous, current):

    points = cv2.goodFeaturesToTrack(
        previous,
        maxCorners=300,
        qualityLevel=0.01,
        minDistance=15
    )

    if points is None or len(points) < 8:
        return None

    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        previous,
        current,
        points,
        None,
        winSize=(31, 31),
        maxLevel=3
    )

    if tracked is None:
        return None

    valid = status.ravel() == 1

    old = points.reshape(-1, 2)[valid]
    new = tracked.reshape(-1, 2)[valid]

    if len(old) < 8:
        return None

    matrix, inliers = cv2.estimateAffinePartial2D(
        old,
        new,
        method=cv2.RANSAC,
        ransacReprojThreshold=4
    )

    if matrix is None or inliers is None:
        return None

    if np.sum(inliers) < 8:
        return None

    return matrix


def transform(point, matrix):

    return matrix @ np.array([
        point[0],
        point[1],
        1.0
    ])


# Estimate how much a candidate moved
# independently of the camera.

def candidate_motion(point, previous_candidates, matrix):

    if matrix is None or not previous_candidates:
        return None

    distances = [
        np.linalg.norm(
            point - transform(candidate["point"], matrix)
        )
        for candidate in previous_candidates
    ]

    return min(distances)


def main():

    tracknet_positions = load_positions(TRACKNET)

    cap = cv2.VideoCapture(VIDEO)

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    writer = cv2.VideoWriter(
        OUTPUT,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create output video.")

    previous_gray = None
    previous_candidates = []

    last_position = None
    velocity = np.zeros(2)
    missing = 0

    frame_num = 0
    detected_frames = 0
    recovered_frames = 0

    rows = []

    while True:

        success, image = cap.read()

        if not success:
            break

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        candidates, _ = detect_ball_candidates(image)

        tracknet = tracknet_positions.get(frame_num)

        matrix = None

        if previous_gray is not None:

            matrix = camera_motion(
                previous_gray,
                gray
            )

        predicted = None
        compensated_previous = None

        if last_position is not None and matrix is not None:

            compensated_previous = transform(
                last_position,
                matrix
            )

            velocity = matrix[:, :2] @ velocity

            predicted = compensated_previous + velocity

        # Evaluate each color candidate.

        scored = []

        for candidate in candidates:

            point = candidate["point"]

            motion = candidate_motion(
                point,
                previous_candidates,
                matrix
            )

            agreement = (
                tracknet is not None
                and np.linalg.norm(point - tracknet) < 30
            )

            # Reject apparently stationary balls.

            if motion is not None and motion < 3:

                continue

            # Without camera compensation, require
            # agreement between both detectors.

            if motion is None and not agreement:
                continue

            # Do not initialize from arbitrary
            # moving color candidates.

            if predicted is None and not agreement:
                if motion is None or motion < 12:
                    continue 

            score = 0.0

            if agreement:
                score += 45

            if motion is not None:
                score += min(motion, 20)
                if predicted is None and motion >= 12:
                    score += 15

            if predicted is not None:

                distance = np.linalg.norm(
                    point - predicted
                )

                limit = min(
                    220,
                    100 + 25 * missing
                )

                if distance > limit:
                    continue

                score += 50 * (
                    1 - distance / limit
                )

            scored.append(
                (score, point, agreement)
            )

        scored.sort(
            key=lambda item: item[0],
            reverse=True
        )

        selected = None
        source = "Missing"

        if scored:

            best_score, point, agreement = scored[0]

            # Avoid selecting ambiguous candidates.

            ambiguous = False

            if len(scored) > 1:

                second_score, second_point, _ = scored[1]

                ambiguous = (
                    best_score - second_score < 5
                    and np.linalg.norm(
                        point - second_point
                    ) > 20
                )

            if best_score >= 25 and not ambiguous:

                selected = point

                source = (
                    "TrackNet + Color"
                    if agreement
                    else "Color + Motion"
                )

        # Update tracking state.

        if selected is not None:

            detected_frames += 1

            if tracknet is None:
                recovered_frames += 1

            if compensated_previous is not None:

                displacement = (
                    selected - compensated_previous
                )

                velocity = (
                    0.5 * velocity
                    + 0.5 * displacement
                )

            else:

                velocity = np.zeros(2)

            last_position = selected.copy()
            missing = 0

        else:

            missing += 1

            # Keep prediction state briefly,
            # but do not export invented detections.

            if predicted is not None and missing <= 3:

                last_position = predicted

            else:

                last_position = None
                velocity = np.zeros(2)

        # Save selected ball observations.

        rows.append({
            "frame": frame_num,
            "time_sec": frame_num / fps,
            "ball_x_img": (
                float(selected[0])
                if selected is not None else ""
            ),
            "ball_y_img": (
                float(selected[1])
                if selected is not None else ""
            ),
            "source": source
        })

        # Draw original TrackNet detection.

        if tracknet is not None:

            cv2.circle(
                image,
                tuple(tracknet.astype(int)),
                20,
                (255, 255, 0),
                2
            )

        # Draw selected hybrid detection.

        if selected is not None:

            cv2.circle(
                image,
                tuple(selected.astype(int)),
                15,
                (0, 255, 0),
                4
            )

        cv2.rectangle(
            image,
            (0, 0),
            (min(width, 1100), 110),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            image,
            f"Frame {frame_num} | {source}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0)
            if selected is not None
            else (0, 165, 255),
            2
        )

        cv2.putText(
            image,
            "Green: hybrid ball | Cyan: original TrackNet",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        writer.write(image)

        previous_gray = gray
        previous_candidates = candidates

        frame_num += 1

        if frame_num % 50 == 0:
            print(f"Processed {frame_num}")

    cap.release()
    writer.release()

    with open(OUTPUT_CSV, "w", newline="") as file:

        csv_writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame",
                "time_sec",
                "ball_x_img",
                "ball_y_img",
                "source"
            ]
        )

        csv_writer.writeheader()
        csv_writer.writerows(rows)

    print("\nHYBRID TRACKING RESULTS")
    print(f"Total frames: {frame_num}")
    print(f"Hybrid detections: {detected_frames}")
    print(f"Recovered without TrackNet: {recovered_frames}")

    if frame_num:

        print(
            f"Coverage: "
            f"{100 * detected_frames / frame_num:.1f}%"
        )

    print(f"Saved CSV: {OUTPUT_CSV}")
    print(f"Saved video: {OUTPUT}")


if __name__ == "__main__":
    main()
