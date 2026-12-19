import argparse
import csv
import cv2
import numpy as np

from ultralytics import YOLO
from court_reference import CourtReference


# Same class mapping used by your existing script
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


def find_direction_change_candidates(
    points,
    min_angle_change=35,
    min_gap_frames=6,
    min_speed=2
):
    candidates = []
    last_event = -999

    for i in range(2, len(points) - 2):
        prev = points[i - 2]
        curr = points[i]
        nxt = points[i + 2]

        # Require nearby frames
        if curr["frame"] - prev["frame"] > 3:
            continue

        if nxt["frame"] - curr["frame"] > 3:
            continue

        # Velocity before event
        v1 = np.array([
            curr["x"] - prev["x"],
            curr["y"] - prev["y"]
        ])

        # Velocity after event
        v2 = np.array([
            nxt["x"] - curr["x"],
            nxt["y"] - curr["y"]
        ])

        speed1 = np.linalg.norm(v1)
        speed2 = np.linalg.norm(v2)

        if speed1 < min_speed or speed2 < min_speed:
            continue

        # Angle between incoming and outgoing trajectory
        cos_angle = np.dot(v1, v2) / (speed1 * speed2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        angle = np.degrees(np.arccos(cos_angle))

        if (
            angle >= min_angle_change
            and curr["frame"] - last_event >= min_gap_frames
        ):
            candidates.append(curr)
            last_event = curr["frame"]

    return candidates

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
    Distance from ball point to nearest point on player bounding box.

    Returns 0 if ball is already inside the box.
    """

    x1, y1, x2, y2 = box

    closest_x = max(x1, min(x, x2))
    closest_y = max(y1, min(y, y2))

    dx = x - closest_x
    dy = y - closest_y

    return np.sqrt(dx * dx + dy * dy)


def near_player(x, y, player_boxes, margin):
    if not player_boxes:
        return False, None

    distances = [
        distance_to_box(x, y, box)
        for box in player_boxes
    ]

    minimum = min(distances)

    return minimum <= margin, minimum


def get_homography(boxes, court_ref):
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

        img_pts.append([cx, cy])
        ref_pts.append(
            list(court_ref.court_conf[mapped_id])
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

    ball = np.array(
        [[[ball_x, ball_y]]],
        dtype=np.float32
    )

    court_point = cv2.perspectiveTransform(
        ball,
        H_inv
    )[0][0]

    return (
        float(court_point[0]),
        float(court_point[1])
    )


def classify_singles(x, y):
    """
    Reference court runs approximately from 0 -> 1.

    Singles court is narrower than doubles:
    singles width = 8.23m
    doubles width = 10.97m
    """

    singles_ratio = 8.23 / 10.97
    margin = (1.0 - singles_ratio) / 2.0

    left = margin
    right = 1.0 - margin

    if left <= x <= right and 0.0 <= y <= 1.0:
        return "IN"

    return "OUT"


def classify_doubles(x, y):
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return "IN"

    return "OUT"


def main(
    video_path,
    csv_path,
    yolo_path,
    match_type,
    player_margin
):
    print("Loading ball coordinates...")

    points = load_ball_csv(csv_path)

    print(f"Tracked ball positions: {len(points)}")

    candidates = find_direction_change_candidates(points)

    print(f"Possible contact events: {len(candidates)}")
    print()

    model = YOLO(yolo_path)
    court_ref = CourtReference()

    cap = cv2.VideoCapture(video_path)

    results_output = []

    for event in candidates:

        frame_num = event["frame"]
        ball_x = event["x"]
        ball_y = event["y"]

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

        # --------------------------------
        # 1. Check proximity to a player
        # --------------------------------

        players = get_player_boxes(boxes)

        is_near_player, player_distance = near_player(
            ball_x,
            ball_y,
            players,
            player_margin
        )

        if is_near_player:
            event_type = "HIT"

            print(
                f"Frame {frame_num}: HIT "
                f"(ball {player_distance:.1f}px from player)"
            )

            results_output.append([
                frame_num,
                ball_x,
                ball_y,
                "HIT",
                "",
                "",
                ""
            ])

            continue

        # --------------------------------
        # 2. Otherwise treat as bounce
        # --------------------------------

        H = get_homography(
            boxes,
            court_ref
        )

        if H is None:
            print(
                f"Frame {frame_num}: possible BOUNCE "
                "(court mapping failed)"
            )

            continue

        court_point = map_ball_to_court(
            ball_x,
            ball_y,
            H
        )

        if court_point is None:
            continue

        court_x, court_y = court_point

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
            f"Frame {frame_num}: BOUNCE "
            f"court=({court_x:.3f}, {court_y:.3f}) "
            f"=> {call}"
        )

        results_output.append([
            frame_num,
            ball_x,
            ball_y,
            "BOUNCE",
            court_x,
            court_y,
            call
        ])

    cap.release()

    # --------------------------------
    # Save detected events
    # --------------------------------

    output_csv = "output-videos/events.csv"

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
            "event",
            "court_x",
            "court_y",
            "call"
        ])

        writer.writerows(results_output)

    print()
    print(f"Event CSV saved to: {output_csv}")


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
        choices=["singles", "doubles"],
        default="singles"
    )

    parser.add_argument(
        "--player_margin",
        type=float,
        default=120,
        help="Pixel distance from player box that counts as a hit"
    )

    args = parser.parse_args()

    main(
        args.video_path,
        args.csv_path,
        args.yolo_model,
        args.match_type,
        args.player_margin
    )
