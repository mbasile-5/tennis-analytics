import argparse
import cv2
import numpy as np


clicked_points = []


def click_event(event, x, y, flags, param):
    global clicked_points

    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y))
        print(f"Point {len(clicked_points)}: ({x}, {y})")


def main(video_path, frame_num, output_path):
    global clicked_points

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise ValueError("Could not read requested video frame.")

    display = frame.copy()

    print()
    print("Click these four DOUBLES court corners in this exact order:")
    print("1. Far-left baseline corner")
    print("2. Far-right baseline corner")
    print("3. Near-right baseline corner")
    print("4. Near-left baseline corner")
    print()
    print("Press q when all four points are selected.")
    print("Press r to reset points.")

    cv2.namedWindow("Court Calibration")
    cv2.setMouseCallback("Court Calibration", click_event)

    while True:
        display = frame.copy()

        for i, (x, y) in enumerate(clicked_points):
            cv2.circle(display, (x, y), 8, (0, 0, 255), -1)

            cv2.putText(
                display,
                str(i + 1),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow("Court Calibration", display)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            clicked_points = []
            print("Reset points.")

        elif key == ord("q"):
            break

    cv2.destroyAllWindows()

    if len(clicked_points) != 4:
        raise ValueError(
            f"Expected exactly 4 points, but got {len(clicked_points)}."
        )

    image_points = np.array(
        clicked_points,
        dtype=np.float32
    )

    # Normalized doubles court:
    #
    # (0,0) -------- (1,0)
    #   |              |
    #   |              |
    # (0,1) -------- (1,1)
    #
    court_points = np.array([
        [0.0, 0.0],   # far-left
        [1.0, 0.0],   # far-right
        [1.0, 1.0],   # near-right
        [0.0, 1.0]    # near-left
    ], dtype=np.float32)

    # This maps IMAGE -> COURT
    H = cv2.getPerspectiveTransform(
        image_points,
        court_points
    )

    np.save(output_path, H)

    print()
    print("Calibration saved.")
    print(f"Homography: {output_path}")
    print()
    print(H)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--frame",
        type=int,
        default=0
    )

    parser.add_argument(
        "--output",
        default="output-videos/court_homography.npy"
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        frame_num=args.frame,
        output_path=args.output
    )
