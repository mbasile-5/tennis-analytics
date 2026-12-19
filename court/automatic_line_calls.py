import csv
from pathlib import Path

import cv2
import numpy as np

from evaluate_court_model import LEFT, RIGHT, LENGTH


EVENTS_PATH = "output-videos/courtside_1_events.csv"

BALL_PATH = "output-videos/courtside_1_ball_coordinates.csv"

MAPPING_PATH = "output-videos/courtside_1_final_court.npz"

VIDEO_PATH = "output-videos/courtside_1_final_court.mp4"

OUTPUT_CSV = "output-videos/courtside_1_automatic_calls.csv"

OUTPUT_VIDEO = "output-videos/courtside_1_automatic_calls.mp4"

# Experimental uncertainty margin in meters
MARGIN = 0.30


# Load automatically generated court mappings

with np.load(MAPPING_PATH) as data:

    mappings = {
        int(frame): {
            "H": H,
            "inliers": int(count),
            "source": str(source)
        }
        for frame, H, count, source in zip(
            data["frames"],
            data["homographies"],
            data["inlier_counts"],
            data["sources"]
        )
    }


# Load TrackNet ball coordinates

ball_positions = {}

with open(BALL_PATH) as file:

    for row in csv.DictReader(file):

        try:

            x = float(row["ball_x_img"])
            y = float(row["ball_y_img"])

            if np.isfinite([x, y]).all():

                ball_positions[int(row["frame"])] = (x, y)

        except (ValueError, TypeError):

            continue


# Load previously detected bounce and hit candidates

with open(EVENTS_PATH) as file:

    events = list(csv.DictReader(file))


# Convert image coordinates to court coordinates

def image_to_court(x, y, H):

    try:

        point = np.linalg.solve(
            H,
            np.array([x, y, 1.0])
        )

    except np.linalg.LinAlgError:

        return None

    if not np.isfinite(point).all():

        return None

    if abs(point[2]) < 1e-9:

        return None

    return point[:2] / point[2]


# Determine whether a bounce is inside
# the regulation singles court

def classify_bounce(x, y):

    signed_distance = min(
        x - LEFT,
        RIGHT - x,
        y,
        LENGTH - y
    )

    if abs(signed_distance) <= MARGIN:

        return "UNKNOWN", signed_distance

    if signed_distance > 0:

        return "IN", signed_distance

    return "OUT", signed_distance


# Generate automatic line calls

results = []

print("\nAUTOMATIC LINE CALLS\n")

for event in events:

    frame = int(event["frame"])

    if event["event"] != "BOUNCE":

        continue

    x = float(event["ball_x"])
    y = float(event["ball_y"])

    result = {
        "frame": frame,
        "ball_x": x,
        "ball_y": y,
        "court_x": "",
        "court_y": "",
        "estimated_call": "UNKNOWN",
        "distance_to_boundary": "",
        "inliers": "",
        "source": "",
        "confidence": "Unavailable"
    }

    # Use the EXACT bounce frame.
    # Do not reuse a nearby homography from
    # a different camera position.

    mapping = mappings.get(frame)

    if mapping is not None:

        point = image_to_court(
            x,
            y,
            mapping["H"]
        )

        result["inliers"] = mapping["inliers"]
        result["source"] = mapping["source"]

        if point is not None:

            court_x, court_y = point

            call, distance = classify_bounce(
                court_x,
                court_y
            )

            result["court_x"] = round(float(court_x), 3)
            result["court_y"] = round(float(court_y), 3)

            result["distance_to_boundary"] = round(
                float(distance), 3
            )

            result["estimated_call"] = call

            if mapping["inliers"] <= 4:

                result["confidence"] = "Provisional"

            elif "Perspective" in mapping["source"]:

                result["confidence"] = "Preferred"

            else:

                result["confidence"] = "Low"

    results.append(result)

    print(f"Bounce frame: {frame}")

    print(
        f"Court position: "
        f"({result['court_x']}, {result['court_y']})"
    )

    print(f"Estimated call: {result['estimated_call']}")
    print(f"Inliers: {result['inliers']}")
    print(f"Mapping: {result['source']}")
    print(f"Confidence: {result['confidence']}")
    print()


# Export new results without overwriting
# our previous manually calibrated calls

fields = [
    "frame",
    "ball_x",
    "ball_y",
    "court_x",
    "court_y",
    "estimated_call",
    "distance_to_boundary",
    "inliers",
    "source",
    "confidence"
]

with open(OUTPUT_CSV, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(results)


# Generate video overlay

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    raise ValueError("Could not open court mapping video.")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():

    cap.release()
    raise ValueError("Could not create output video.")

calls = {
    result["frame"]: result
    for result in results
}

events_by_frame = {
    int(event["frame"]): event
    for event in events
}

frame_num = 0
last_call = None
last_event = None

colors = {
    "IN": (0, 255, 0),
    "OUT": (0, 0, 255),
    "UNKNOWN": (0, 200, 255)
}

while True:

    success, frame = cap.read()

    if not success:

        break

    # Draw current ball position

    if frame_num in ball_positions:

        x, y = ball_positions[frame_num]

        cv2.circle(
            frame,
            (int(x), int(y)),
            12,
            (0, 255, 255),
            3
        )

    # Update current event

    if frame_num in events_by_frame:

        last_event = events_by_frame[frame_num]

    # Update line call when a bounce occurs

    if frame_num in calls:

        last_call = calls[frame_num]

        x = int(last_call["ball_x"])
        y = int(last_call["ball_y"])

        color = colors[last_call["estimated_call"]]

        cv2.circle(
            frame,
            (x, y),
            28,
            color,
            5
        )

    # Display the latest line call

    box_y = height - 155

    cv2.rectangle(
        frame,
        (0, box_y),
        (min(width, 1000), height),
        (0, 0, 0),
        -1
    )

    if last_call is not None:

        call = last_call["estimated_call"]
        color = colors[call]

        cv2.putText(
            frame,
            f"LAST BOUNCE: {call}",
            (20, box_y + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            color,
            3
        )

        cv2.putText(
            frame,
            f"Frame {last_call['frame']} | "
            f"Confidence: {last_call['confidence']}",
            (20, box_y + 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

    else:

        cv2.putText(
            frame,
            "Waiting for bounce...",
            (20, box_y + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2
        )

    if last_event is not None:

        cv2.putText(
            frame,
            f"Latest event: {last_event['event']}",
            (20, box_y + 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

    writer.write(frame)

    frame_num += 1

cap.release()
writer.release()

print(f"Saved CSV: {OUTPUT_CSV}")
print(f"Saved video: {OUTPUT_VIDEO}")
