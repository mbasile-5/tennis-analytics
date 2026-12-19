import argparse
import os
import cv2


def main(video_path, output_dir, every_n_frames):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    frame_num = 0
    saved = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_num % every_n_frames == 0:
            output_path = os.path.join(
                output_dir,
                f"frame_{frame_num:04d}.jpg"
            )

            cv2.imwrite(
                output_path,
                frame
            )

            print(
                f"Saved frame {frame_num}: "
                f"{output_path}"
            )

            saved += 1

        frame_num += 1

    cap.release()

    print()
    print(f"Video frames: {total_frames}")
    print(f"Training images saved: {saved}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--output_dir",
        default="dataset/court_landmarks/images"
    )

    parser.add_argument(
        "--every",
        type=int,
        default=5
    )

    args = parser.parse_args()

    main(
        video_path=args.video_path,
        output_dir=args.output_dir,
        every_n_frames=args.every
    )
