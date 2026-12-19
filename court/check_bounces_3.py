import argparse
import csv
import cv2
import numpy as np

from ultralytics import YOLO
from court_reference import CourtReference


REMAPPING = {
    0: 0,
    6: 1,
    7: 2,
    8: 3,
    9: 4,
    10: 5,
    11: 6,
    12: 7,
    13: 8,
    1: 9,
    2: 10,
    3: 11,
    4: 12,
    5: 13,
}

PLAYER_CLASS_ID = 15


def load_ball_csv(csv_path):
    points = []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if not row["ball_x_img"] or not row["ball_y_img"]:
                continue

            points.append({
                "frame": int(row["frame"]),
                "x": float(row["ball_x_img"]),
                "y": float(row["ball_y_img"]),
            })

    return points


def smooth_values(values, window_size=5):
    """
    Simple moving-average smoothing.
    """
    if len(values) < window_size:
        return values.copy()

    kernel = np.ones(window_size) / window_size
    smoothed = np.convolve(values, kernel, mode="same")

    return smoothed


def find_direction_change_candidates(
    points,
    min_angle_change=25,
    min_gap_frames=12,
    window=4,
    smooth_window=5,
    min_speed=2
):
    """
    Find strong trajectory-direction changes.

    This is intended to find possible:
      - racket hits
      - bounces

    Later we use player proximity to decide whether the
    event is probably a HIT or BOUNCE.
    """

    if len(points) < (window * 2 + 1):
        return []

    xs = np.array([p["x"] for p in points], dtype=float)
    ys = np.array([p["y"] for p in points], dtype=float)

    xs_smooth = smooth_values(xs, smooth_window)
    ys_smooth = smooth_values(ys, smooth_window)

    scores = []

    for i in range(window, len(points) - window):

        # Make sure the surrounding tracked points are not
        # separated by large frame gaps.
        prev_frame = points[i - window]["frame"]
        curr_frame = points[i]["frame"]
        next_frame = points[i + window]["frame"]

        if curr_frame - prev_frame > window + 2:
            continue

        if next_frame - curr_frame > window + 2:
            continue

        before = np.array([
            xs_smooth[i] - xs_smooth[i - window],
            ys_smooth[i] - ys_smooth[i - window]
        ])

        after = np.array([
            xs_smooth[i + window] - xs_smooth[i],
            ys_smooth[i + window] - ys_smooth[i]
        ])

        speed_before = np.linalg.norm(before)
        speed_after = np.linalg.norm(after)

        if speed_before < min_speed or speed_after < min_speed:
            scores.append({
                "index": i,
                "angle": 0.0
            })
            continue

        cos_angle = np.dot(before, after) / (
            speed_before * speed_after
        )

        cos_angle = np.clip(
            cos_angle,
            -1.0,
            1.0
        )

        angle = np.degrees(
            np.arccos(cos_angle)
        )

        scores.append({
            "index": i,
            "angle": angle
        })

    # Keep only local angle peaks
    peak_candidates = []

    for j in range(2, len(scores) - 2):

        current = scores[j]
        angle = current["angle"]

        nearby_angles = [
            scores[j - 2]["angle"],
            scores[j - 1]["angle"],
            angle,
            scores[j + 1]["angle"],
            scores[j + 2]["angle"]
        ]

        if (
            angle >= min_angle_change
            and angle == max(nearby_angles)
        ):
            point = points[current["index"]].copy()
            point["angle_change"] = angle

            peak_candidates.append(point)

    # Non-max suppression by frame distance
    final_candidates = []

    for candidate in peak_candidates:

        if not final_candidates:
            final_candidates.append(candidate)
            continue

        frame_gap = (
            candidate["frame"]
            - final_candidates[-1]["frame"]
        )

        if frame_gap >= min_gap_frames:
            final_candidates.append(candidate)

        else:
            # If two candidates are too close together,
            # keep the one with the stronger direction change.
            if (
                candidate["angle_change"]
                >
                final_candidates[-1]["angle_change"]
            ):
                final_candidates[-1] = candidate

    return final_candidates


def get_player_boxes(boxes):
    players = []

    for b in boxes:
        if b.cls.numel() == 0:
            continue

        cls_id = int(b.cls[0])

        if cls_id != PLAYER_CLASS_ID:
            continue

        x1, y1, x2, y2 = b.xyxy[0]

        players.append([
            float(x1),
            float(y1),
            float(x2),
            float(y2)
        ])

    return players


def distance_to_box(x, y, box):
    """
    Distance between the ball point and the nearest
    point on a player's bounding box.

    Returns 0 if ball lies inside the player box.
    """

    x1, y1, x2, y2 = box

    closest_x = min(
        max(x, x1),
        x2
    )

    closest_y = min(
        max(y, y1),
        y2
    )

    dx = x - closest_x
    dy = y - closest_y

    return float(
        np.sqrt(dx * dx + dy * dy)
    )


def near_player(x, y, player_boxes, margin):
    if not player_boxes:
        return False, None

    distances = [
        distance_to_box(
            x,
            y,
            box
        )
        for box in player_boxes
    ]

    minimum = min(distances)

    return minimum <= margin, minimum


def get_homography(boxes, court_ref):
    """
    Same general court-reference -> image homography
    used by the repo's inference code.
    """

    ref_pts = []
    img_pts = []

    for b in boxes:

        if b.cls.numel() == 0:
            continue

        cls_id = int(b.cls[0])

        if cls_id not in REMAPPING:
            continue

        mapped_id = REMAPPING[cls_id]

        x1, y1, x2, y2 = b.xyxy[0]

        cx = float((x1 + x2) / 2)
        cy = float((y1 + y2) / 2)

        img_pts.append([
            cx,
            cy
        ])

        ref_pts.append(
            list(
                court_ref.court_conf[
                    mapped_id
                ]
            )
        )

    if len(ref_pts) < 5:
        return None

    ref_pts = np.array(
        ref_pts,
        dtype=np.float32
    ).reshape(-1, 1, 2)

    img_pts = np.array(
        img_pts,
        dtype=np.float32
    ).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(
        ref_pts,
        img_pts,
        cv2.RANSAC,
        5.0
    )

    return H


def map_ball_to_court(ball_x, ball_y, H):
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None

    ball_pt = np.array(
        [[[ball_x, ball_y]]],
        dtype=np.float32
    )

    court_pt = cv2.perspectiveTransform(
        ball_pt,
        H_inv
    )[0][0]

    return (
        float(court_pt[0]),
        float(court_pt[1])
    )


def classify_singles(court_x, court_y):
    """
    CourtReference is treated as normalized 0 -> 1.

    Singles width = 8.23 m
    Doubles width = 10.97 m
    """

    singles_ratio = 8.23 / 10.97

    side_margin = (
        1.0 - singles_ratio
    ) / 2.0

    left = side_margin
    right = 1.0 - side_margin

    if (
        left <= court_x <= right
        and
        0.0 <= court_y <= 1.0
    ):
        return "IN"

    return "OUT"


def classify_doubles(court_x, court_y):

    if (
        0.0 <= court_x <= 1.0
        and
        0.0 <= court_y <= 1.0
    ):
        return "IN"

    return "OUT"


def main(
    video_path,
    csv_path,
    yolo_path,
    match_type,
    player_margin,
    min_angle_change,
    min_gap_frames
):

    print("Loading ball coordinates...")

    points = load_ball_csv(
        csv_path
    )

    print(
        f"Tracked ball positions: "
        f"{len(points)}"
    )

    candidates = (
        find_direction_change_candidates(
            points,
            min_angle_change=min_angle_change,
            min_gap_frames=min_gap_frames
        )
    )

    print(
        f"Possible contact events: "
        f"{len(candidates)}"
    )

    print()

    model = YOLO(
        yolo_path
    )

    court_ref = CourtReference()

    cap = cv2.VideoCapture(
        video_path
    )

    results_output = []

    for event in candidates:

        frame_num = event["frame"]

        ball_x = event["x"]
        ball_y = event["y"]

        angle_change = (
            event["angle_change"]
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_num
        )

        success, frame = cap.read()

        if not success:
            continue

        result = model(
            frame,
            conf=0.25,
            verbose=False
        )[0]

        boxes = result.boxes

        # -----------------------------
        # 1. Look for nearby player
        # -----------------------------

        players = get_player_boxes(
            boxes
        )

        is_near_player, player_distance = (
            near_player(
                ball_x,
                ball_y,
                players,
                player_margin
            )
        )

        if is_near_player:

            print(
                f"Frame {frame_num}: "
                f"HIT "
                f"(angle={angle_change:.1f}°, "
                f"ball {player_distance:.1f}px "
                f"from player)"
            )

            results_output.append([
                frame_num,
                ball_x,
                ball_y,
                angle_change,
                player_distance,
                "HIT",
                "",
                "",
                ""
            ])

            continue

        # -----------------------------
        # 2. Otherwise test as bounce
        # -----------------------------

        H = get_homography(
            boxes,
            court_ref
        )

        if H is None:

            print(
                f"Frame {frame_num}: "
                f"possible BOUNCE "
                f"(angle={angle_change:.1f}°, "
                f"court mapping failed)"
            )

            results_output.append([
                frame_num,
                ball_x,
                ball_y,
                angle_change,
                "",
                "UNKNOWN",
                "",
                "",
                ""
            ])

            continue

        court_point = map_ball_to_court(
            ball_x,
            ball_y,
            H
        )

        if court_point is None:
            continue

        court_x, court_y = (
            court_point
        )

        if match_type == "singles":

            call = classify_singles(
                court_x,
                court_y
            )

        else:

            call = classify_doubles(
                court_x,
                court_y
            )

        print(
            f"Frame {frame_num}: "
            f"BOUNCE "
            f"(angle={angle_change:.1f}°) "
            f"court=({court_x:.3f}, "
            f"{court_y:.3f}) "
            f"=> {call}"
        )

        results_output.append([
            frame_num,
            ball_x,
            ball_y,
            angle_change,
            player_distance
            if player_distance is not None
            else "",
            "BOUNCE",
            court_x,
            court_y,
            call
        ])

    cap.release()

    # -----------------------------
    # Save results
    # -----------------------------

    output_csv = (
        "output-videos/"
        "events_3.csv"
    )

    with open(
        output_csv,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "frame",
            "ball_x",
            "ball_y",
            "angle_change",
            "player_distance",
            "event",
            "court_x",
            "court_y",
            "call"
        ])

        writer.writerows(
            results_output
        )

    print()

    print(
        f"Event CSV saved to: "
        f"{output_csv}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--csv_path",
        required=True
    )

    parser.add_argument(
        "--yolo_model",
        required=True
    )

    parser.add_argument(
        "--match_type",
        choices=[
            "singles",
            "doubles"
        ],
        default="singles"
    )

    parser.add_argument(
        "--player_margin",
        type=float,
        default=60,
        help=(
            "Pixel distance from a player "
            "bounding box that counts as a hit"
        )
    )

    parser.add_argument(
        "--min_angle_change",
        type=float,
        default=25,
        help=(
            "Minimum trajectory direction "
            "change in degrees"
        )
    )

    parser.add_argument(
        "--min_gap_frames",
        type=int,
        default=12,
        help=(
            "Minimum frame spacing between "
            "contact candidates"
        )
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        csv_path=args.csv_path,
        yolo_path=args.yolo_model,
        match_type=args.match_type,
        player_margin=args.player_margin,
        min_angle_change=args.min_angle_change,
        min_gap_frames=args.min_gap_frames
    )
