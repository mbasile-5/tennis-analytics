import argparse
import csv
import cv2
import numpy as np

from ultralytics import YOLO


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
    kernel = np.ones(window_size) / window_size
    return np.convolve(values, kernel, mode="same")


def find_direction_change_candidates(
    points,
    min_angle_change=25,
    min_gap_frames=12,
    window=4,
    smooth_window=5,
    min_speed=2
):
    if len(points) < window * 2 + 1:
        return []

    xs = np.array([p["x"] for p in points], dtype=float)
    ys = np.array([p["y"] for p in points], dtype=float)

    xs_smooth = smooth_values(xs, smooth_window)
    ys_smooth = smooth_values(ys, smooth_window)

    scores = []

    for i in range(window, len(points) - window):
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

        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        angle = np.degrees(np.arccos(cos_angle))

        scores.append({
            "index": i,
            "angle": angle
        })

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
    x1, y1, x2, y2 = box

    closest_x = min(max(x, x1), x2)
    closest_y = min(max(y, y1), y2)

    dx = x - closest_x
    dy = y - closest_y

    return float(np.sqrt(dx * dx + dy * dy))


def near_player(x, y, player_boxes, margin):
    if not player_boxes:
        return False, None

    distances = [
        distance_to_box(x, y, box)
        for box in player_boxes
    ]

    minimum = min(distances)

    return minimum <= margin, minimum


def map_ball_to_court(ball_x, ball_y, H):
    ball_pt = np.array(
        [[[ball_x, ball_y]]],
        dtype=np.float32
    )

    court_pt = cv2.perspectiveTransform(
        ball_pt,
        H
    )[0][0]

    return (
        float(court_pt[0]),
        float(court_pt[1])
    )


def classify_singles(court_x, court_y):
    singles_ratio = 8.23 / 10.97
    side_margin = (1.0 - singles_ratio) / 2.0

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
    homography_path,
    output_csv,
    match_type,
    player_margin,
    min_angle_change,
    min_gap_frames
):
    print("Loading ball coordinates...")

    points = load_ball_csv(csv_path)

    print(f"Tracked ball positions: {len(points)}")

    candidates = find_direction_change_candidates(
        points,
        min_angle_change=min_angle_change,
        min_gap_frames=min_gap_frames
    )

    print(f"Possible contact events: {len(candidates)}")
    print()

    print(f"Loading homography: {homography_path}")
    H = np.load(homography_path)

    model = YOLO(yolo_path)

    cap = cv2.VideoCapture(video_path)

    results_output = []

    for event in candidates:
        frame_num = event["frame"]
        ball_x = event["x"]
        ball_y = event["y"]
        angle_change = event["angle_change"]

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

        player_boxes = get_player_boxes(
            result.boxes
        )

        is_near_player, player_distance = near_player(
            ball_x,
            ball_y,
            player_boxes,
            player_margin
        )

        # Map event point to court regardless,
        # so we can inspect where it happened.
        court_x, court_y = map_ball_to_court(
            ball_x,
            ball_y,
            H
        )

        if is_near_player:
            event_type = "HIT"
            call = ""

            print(
                f"Frame {frame_num}: "
                f"HIT "
                f"(angle={angle_change:.1f}°, "
                f"player_dist={player_distance:.1f}px, "
                f"court=({court_x:.3f}, {court_y:.3f}))"
            )

        else:
            event_type = "BOUNCE"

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
                f"court=({court_x:.3f}, {court_y:.3f}) "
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
            event_type,
            court_x,
            court_y,
            call
        ])

    cap.release()

    with open(output_csv, "w", newline="") as f:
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

        writer.writerows(results_output)

    print()
    print(f"Event CSV saved to: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bounce/hit classification using fixed manual court calibration"
    )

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
        "--homography",
        required=True,
        help="Path to manually saved image-to-court homography .npy"
    )

    parser.add_argument(
        "--output_csv",
        default="output-videos/events_4.csv"
    )

    parser.add_argument(
        "--match_type",
        choices=["singles", "doubles"],
        default="singles"
    )

    parser.add_argument(
        "--player_margin",
        type=float,
        default=60
    )

    parser.add_argument(
        "--min_angle_change",
        type=float,
        default=25
    )

    parser.add_argument(
        "--min_gap_frames",
        type=int,
        default=12
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        csv_path=args.csv_path,
        yolo_path=args.yolo_model,
        homography_path=args.homography,
        output_csv=args.output_csv,
        match_type=args.match_type,
        player_margin=args.player_margin,
        min_angle_change=args.min_angle_change,
        min_gap_frames=args.min_gap_frames
    )
