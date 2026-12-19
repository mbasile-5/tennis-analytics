import argparse
import csv
import cv2


def load_events(csv_path):
    events = {}

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            frame = int(row["frame"])

            events[frame] = {
                "event": row["event"],
                "call": row["call"],
                "court_x": row["court_x"],
                "court_y": row["court_y"],
            }

    return events


def main(video_path, events_csv, output_path):
    events = load_events(events_csv)

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    frame_num = 0

    # Most recent event stays active until another event happens
    active_event = None

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Replace the active event only when a new event occurs
        if frame_num in events:
            active_event = events[frame_num]

        # Keep displaying the latest event
        if active_event is not None:
            event_type = active_event["event"]
            call = active_event["call"]

            if event_type == "HIT":
                text = "HIT"

            elif event_type == "BOUNCE":
                if call:
                    text = f"BOUNCE - {call}"
                else:
                    text = "BOUNCE"

            else:
                text = event_type

            # Main event text
            cv2.putText(
                frame,
                text,
                (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 255),
                4,
                cv2.LINE_AA
            )

            # Show court coordinates when available
            court_x = active_event["court_x"]
            court_y = active_event["court_y"]

            if court_x and court_y:
                coord_text = (
                    f"Court: ({float(court_x):.3f}, "
                    f"{float(court_y):.3f})"
                )

                cv2.putText(
                    frame,
                    coord_text,
                    (50, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

        # Always show current frame number
        cv2.putText(
            frame,
            f"Frame: {frame_num}",
            (50, height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        writer.write(frame)

        frame_num += 1

    cap.release()
    writer.release()

    print(f"Annotated video saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Overlay detected tennis events onto a video"
    )

    parser.add_argument(
        "--video_path",
        required=True,
        help="Path to original video"
    )

    parser.add_argument(
        "--events_csv",
        required=True,
        help="Path to events CSV"
    )

    parser.add_argument(
        "--output_path",
        required=True,
        help="Path for annotated output video"
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        events_csv=args.events_csv,
        output_path=args.output_path
    )
