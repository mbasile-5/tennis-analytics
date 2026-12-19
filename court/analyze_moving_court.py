import argparse
import csv
import os

import cv2
import numpy as np

from ultralytics import YOLO


PLAYER_CLASS_ID = 15

COURT_WIDTH = 10.97
COURT_LENGTH = 23.77
SINGLES_WIDTH = 8.23

SINGLES_LEFT = (COURT_WIDTH - SINGLES_WIDTH) / 2.0
SINGLES_RIGHT = COURT_WIDTH - SINGLES_LEFT


# --------------------------------------------------
# Load TrackNet ball coordinates
# --------------------------------------------------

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


# --------------------------------------------------
# Smooth noisy TrackNet coordinates
# --------------------------------------------------

def smooth_values(values, window_size=5):
    kernel = np.ones(window_size) / window_size

    return np.convolve(
        values,
        kernel,
        mode="same"
    )


# --------------------------------------------------
# Find strong trajectory changes
# --------------------------------------------------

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

    xs = np.array(
        [p["x"] for p in points],
        dtype=float
    )

    ys = np.array(
        [p["y"] for p in points],
        dtype=float
    )

    xs_smooth = smooth_values(
        xs,
        smooth_window
    )

    ys_smooth = smooth_values(
        ys,
        smooth_window
    )

    scores = []

    for i in range(
        window,
        len(points) - window
    ):
        prev_frame = points[i - window]["frame"]
        curr_frame = points[i]["frame"]
        next_frame = points[i + window]["frame"]

        # Avoid comparing across large tracking gaps
        if curr_frame - prev_frame > window + 2:
            continue

        if next_frame - curr_frame > window + 2:
            continue

        before = np.array([
            xs_smooth[i]
            - xs_smooth[i - window],

            ys_smooth[i]
            - ys_smooth[i - window]
        ])

        after = np.array([
            xs_smooth[i + window]
            - xs_smooth[i],

            ys_smooth[i + window]
            - ys_smooth[i]
        ])

        speed_before = np.linalg.norm(before)
        speed_after = np.linalg.norm(after)

        if (
            speed_before < min_speed
            or speed_after < min_speed
        ):
            scores.append({
                "index": i,
                "angle": 0.0
            })

            continue

        cos_angle = (
            np.dot(before, after)
            /
            (speed_before * speed_after)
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

    # ----------------------------------------------
    # Keep local angle peaks
    # ----------------------------------------------

    peak_candidates = []

    for j in range(
        2,
        len(scores) - 2
    ):
        current = scores[j]
        angle = current["angle"]

        nearby_angles = [
            scores[j - 2]["angle"],
            scores[j - 1]["angle"],
            angle,
            scores[j + 1]["angle"],
            scores[j + 2]["angle"],
        ]

        if (
            angle >= min_angle_change
            and angle == max(nearby_angles)
        ):
            point = points[
                current["index"]
            ].copy()

            point["angle_change"] = angle

            peak_candidates.append(
                point
            )

    # ----------------------------------------------
    # Prevent several detections for same contact
    # ----------------------------------------------

    final_candidates = []

    for candidate in peak_candidates:
        if not final_candidates:
            final_candidates.append(
                candidate
            )

            continue

        frame_gap = (
            candidate["frame"]
            - final_candidates[-1]["frame"]
        )

        if frame_gap >= min_gap_frames:
            final_candidates.append(
                candidate
            )

        else:
            if (
                candidate["angle_change"]
                >
                final_candidates[-1][
                    "angle_change"
                ]
            ):
                final_candidates[-1] = (
                    candidate
                )

    return final_candidates


# --------------------------------------------------
# Player detection
# --------------------------------------------------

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
        np.sqrt(
            dx * dx + dy * dy
        )
    )


def near_player(
    x,
    y,
    player_boxes,
    margin
):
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

    return (
        minimum <= margin,
        minimum
    )


# --------------------------------------------------
# Calibration loading
# --------------------------------------------------

def load_calibrations(calibration_dir):
    calibrations = []

    for filename in os.listdir(
        calibration_dir
    ):
        if not filename.endswith(".npz"):
            continue

        path = os.path.join(
            calibration_dir,
            filename
        )

        data = np.load(path)

        frame_num = int(
            data["frame"][0]
        )

        H = data["homography"]

        calibrations.append({
            "frame": frame_num,
            "homography": H,
            "path": path
        })

    calibrations.sort(
        key=lambda c: c["frame"]
    )

    return calibrations


def find_nearest_calibration(
    event_frame,
    calibrations
):
    if not calibrations:
        return None

    return min(
        calibrations,
        key=lambda c: abs(
            c["frame"]
            - event_frame
        )
    )


# --------------------------------------------------
# Map image ball point onto court
# --------------------------------------------------

def map_ball_to_court(
    ball_x,
    ball_y,
    H
):
    ball_point = np.array(
        [[[ball_x, ball_y]]],
        dtype=np.float32
    )

    court_point = (
        cv2.perspectiveTransform(
            ball_point,
            H
        )[0][0]
    )

    return (
        float(court_point[0]),
        float(court_point[1])
    )


# --------------------------------------------------
# Court IN / OUT classification
# --------------------------------------------------

def classify_singles(
    court_x,
    court_y
):
    if (
        SINGLES_LEFT
        <= court_x
        <= SINGLES_RIGHT
        and
        0.0
        <= court_y
        <= COURT_LENGTH
    ):
        return "IN"

    return "OUT"


def classify_doubles(
    court_x,
    court_y
):
    if (
        0.0
        <= court_x
        <= COURT_WIDTH
        and
        0.0
        <= court_y
        <= COURT_LENGTH
    ):
        return "IN"

    return "OUT"


# --------------------------------------------------
# Main analysis
# --------------------------------------------------

def main(
    video_path,
    csv_path,
    yolo_path,
    calibration_dir,
    output_csv,
    match_type,
    player_margin,
    min_angle_change,
    min_gap_frames,
    max_calibration_gap
):
    print("Loading ball coordinates...")

    points = load_ball_csv(
        csv_path
    )

    print(
        f"Tracked ball positions: "
        f"{len(points)}"
    )

    print(
        "Finding trajectory-change "
        "candidates..."
    )

    candidates = (
        find_direction_change_candidates(
            points,
            min_angle_change=
                min_angle_change,
            min_gap_frames=
                min_gap_frames
        )
    )

    print(
        f"Possible contact events: "
        f"{len(candidates)}"
    )

    print()

    # ----------------------------------------------
    # Load saved moving-camera calibrations
    # ----------------------------------------------

    calibrations = load_calibrations(
        calibration_dir
    )

    print(
        f"Loaded {len(calibrations)} "
        f"calibrations:"
    )

    print(
        [
            c["frame"]
            for c in calibrations
        ]
    )

    print()

    if not calibrations:
        raise ValueError(
            "No calibration .npz files found."
        )

    # ----------------------------------------------
    # YOLO + video
    # ----------------------------------------------

    model = YOLO(
        yolo_path
    )

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():
        raise ValueError(
            f"Could not open video: "
            f"{video_path}"
        )

    results_output = []

    # ----------------------------------------------
    # Analyze every candidate event
    # ----------------------------------------------

    for candidate in candidates:
        frame_num = candidate["frame"]
        ball_x = candidate["x"]
        ball_y = candidate["y"]
        angle_change = (
            candidate["angle_change"]
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_num
        )

        success, frame = cap.read()

        if not success:
            print(
                f"Could not read frame "
                f"{frame_num}"
            )
            continue

        # ------------------------------------------
        # Detect players
        # ------------------------------------------

        yolo_result = model(
            frame,
            conf=0.25,
            verbose=False
        )[0]

        player_boxes = get_player_boxes(
            yolo_result.boxes
        )

        (
            is_near_player,
            player_distance
        ) = near_player(
            ball_x,
            ball_y,
            player_boxes,
            player_margin
        )

        # ------------------------------------------
        # Find nearest court calibration
        # ------------------------------------------

        calibration = (
            find_nearest_calibration(
                frame_num,
                calibrations
            )
        )

        calibration_frame = (
            calibration["frame"]
        )

        calibration_gap = abs(
            calibration_frame
            - frame_num
        )

        court_x = None
        court_y = None
        call = ""

        # ------------------------------------------
        # HIT
        # ------------------------------------------

        if is_near_player:
            event_type = "HIT"

            print(
                f"Frame {frame_num}: HIT "
                f"(angle="
                f"{angle_change:.1f}°, "
                f"player_dist="
                f"{player_distance:.1f}px)"
            )

        # ------------------------------------------
        # Possible bounce
        # ------------------------------------------

        else:
            event_type = "BOUNCE"

            # If camera has moved too much since
            # nearest calibration, don't trust it.
            if (
                calibration_gap
                > max_calibration_gap
            ):
                call = "UNKNOWN"

                print(
                    f"Frame {frame_num}: "
                    f"BOUNCE "
                    f"(angle="
                    f"{angle_change:.1f}°) "
                    f"=> UNKNOWN "
                    f"(nearest calibration "
                    f"frame "
                    f"{calibration_frame}, "
                    f"gap={calibration_gap})"
                )

            else:
                H = calibration[
                    "homography"
                ]

                (
                    court_x,
                    court_y
                ) = map_ball_to_court(
                    ball_x,
                    ball_y,
                    H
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
                    f"(angle="
                    f"{angle_change:.1f}°) "
                    f"court=("
                    f"{court_x:.3f}, "
                    f"{court_y:.3f}) "
                    f"=> {call} "
                    f"[calibration frame "
                    f"{calibration_frame}, "
                    f"gap={calibration_gap}]"
                )

        # ------------------------------------------
        # Save event row
        # ------------------------------------------

        results_output.append([
            frame_num,
            ball_x,
            ball_y,
            angle_change,

            (
                player_distance
                if player_distance
                is not None
                else ""
            ),

            event_type,

            (
                court_x
                if court_x is not None
                else ""
            ),

            (
                court_y
                if court_y is not None
                else ""
            ),

            call,
            calibration_frame,
            calibration_gap
        ])

    cap.release()

    # ----------------------------------------------
    # Write CSV
    # ----------------------------------------------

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
            "call",
            "calibration_frame",
            "calibration_gap"
        ])

        writer.writerows(
            results_output
        )

    print()
    print(
        f"Event CSV saved to: "
        f"{output_csv}"
    )


# --------------------------------------------------
# Command line arguments
# --------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Analyze tennis events from a "
            "moving courtside camera using "
            "manual court calibration keyframes."
        )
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
        "--calibration_dir",
        required=True
    )

    parser.add_argument(
        "--output_csv",
        default=(
            "output-videos/"
            "moving_events.csv"
        )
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

    parser.add_argument(
        "--max_calibration_gap",
        type=int,
        default=30,
        help=(
            "Maximum number of frames "
            "between an event and its "
            "nearest calibration before "
            "the court call becomes UNKNOWN."
        )
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        csv_path=args.csv_path,
        yolo_path=args.yolo_model,
        calibration_dir=
            args.calibration_dir,
        output_csv=args.output_csv,
        match_type=args.match_type,
        player_margin=
            args.player_margin,
        min_angle_change=
            args.min_angle_change,
        min_gap_frames=
            args.min_gap_frames,
        max_calibration_gap=
            args.max_calibration_gap
    )
