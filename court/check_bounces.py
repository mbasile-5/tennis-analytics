import argparse
import csv
import cv2
import numpy as np

from ultralytics import YOLO
from court_reference import CourtReference


REMAPPING = {
    0: 0, 6: 1, 7: 2, 8: 3, 9: 4, 10: 5, 11: 6,
    12: 7, 13: 8, 1: 9, 2: 10, 3: 11, 4: 12, 5: 13
}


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
        ref_pts.append(list(court_ref.court_conf[mapped_id]))

    if len(ref_pts) < 5:
        return None

    ref_pts = np.array(ref_pts, dtype=np.float32).reshape(-1, 1, 2)
    img_pts = np.array(img_pts, dtype=np.float32).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(
        ref_pts,
        img_pts,
        cv2.RANSAC,
        5.0
    )

    return H


def load_ball_csv(csv_path):
    rows = []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if not row["ball_x_img"] or not row["ball_y_img"]:
                continue

            rows.append({
                "frame": int(row["frame"]),
                "x": float(row["ball_x_img"]),
                "y": float(row["ball_y_img"])
            })

    return rows


def find_bounce_candidates(points, min_gap_frames=12, min_vertical_change=5):
    bounces = []
    last_bounce_frame = -999

    for i in range(2, len(points) - 2):
        p2 = points[i - 2]
        p1 = points[i - 1]
        curr = points[i]
        n1 = points[i + 1]
        n2 = points[i + 2]

        # Require consecutive frames
        frames = [p2["frame"], p1["frame"], curr["frame"], n1["frame"], n2["frame"]]
        if any(frames[j + 1] - frames[j] != 1 for j in range(4)):
            continue

        # Ball should be moving downward before bounce
        before_1 = curr["y"] - p1["y"]
        before_2 = p1["y"] - p2["y"]

        # Ball should be moving upward after bounce
        after_1 = n1["y"] - curr["y"]
        after_2 = n2["y"] - n1["y"]

        moving_down_before = (
            before_1 > min_vertical_change and
            before_2 > 0
        )

        moving_up_after = (
            after_1 < -min_vertical_change and
            after_2 < 0
        )

        # Avoid detecting several nearby frames as separate bounces
        far_enough_from_last = (
            curr["frame"] - last_bounce_frame >= min_gap_frames
        )

        if moving_down_before and moving_up_after and far_enough_from_last:
            bounces.append(curr)
            last_bounce_frame = curr["frame"]

    return bounces

def classify_singles(court_x, court_y):
    singles_ratio = 8.23 / 10.97
    side_margin = (1.0 - singles_ratio) / 2.0

    left = side_margin
    right = 1.0 - side_margin

    if left <= court_x <= right and 0.0 <= court_y <= 1.0:
        return "IN"

    return "OUT"


def classify_doubles(court_x, court_y):
    if 0.0 <= court_x <= 1.0 and 0.0 <= court_y <= 1.0:
        return "IN"

    return "OUT"


def main(video_path, csv_path, yolo_path, match_type):
    points = load_ball_csv(csv_path)

    print(f"Loaded {len(points)} tracked ball positions")

    bounces = find_bounce_candidates(points)

    print(f"Found {len(bounces)} possible bounce frames")

    cap = cv2.VideoCapture(video_path)

    model = YOLO(yolo_path)
    court_ref = CourtReference()

    for bounce in bounces:
        frame_num = bounce["frame"]

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)

        ret, frame = cap.read()

        if not ret:
            continue

        results = model(
            frame,
            conf=0.25,
            verbose=False
        )[0]

        H = get_homography(
            results.boxes,
            court_ref
        )

        if H is None:
            print(
                f"Frame {frame_num}: "
                "could not compute court homography"
            )
            continue

        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            continue

        ball_pt = np.array(
            [[[bounce["x"], bounce["y"]]]],
            dtype=np.float32
        )

        court_pt = cv2.perspectiveTransform(
            ball_pt,
            H_inv
        )[0][0]

        court_x = float(court_pt[0])
        court_y = float(court_pt[1])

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
            f"image=({bounce['x']:.1f}, {bounce['y']:.1f}) "
            f"court=({court_x:.3f}, {court_y:.3f}) "
            f"=> {call}"
        )

    cap.release()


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

    args = parser.parse_args()

    main(
        args.video_path,
        args.csv_path,
        args.yolo_model,
        args.match_type
    )
