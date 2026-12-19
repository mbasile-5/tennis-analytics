import argparse
import os
import subprocess


def run_command(command):
    print("\nRunning:")
    print(" ".join(command))
    print()

    subprocess.run(
        command,
        check=True
    )


def main(
    video_path,
    tracknet_model,
    yolo_model,
    output_dir,
    match_type,
    player_margin,
    min_angle_change,
    min_gap_frames
):
    os.makedirs(output_dir, exist_ok=True)

    video_name = os.path.splitext(
        os.path.basename(video_path)
    )[0]

    ball_csv = os.path.join(
        output_dir,
        f"{video_name}_ball_coordinates.csv"
    )

    events_csv = os.path.join(
        output_dir,
        "events_3.csv"
    )

    overlay_video = os.path.join(
        output_dir,
        f"{video_name}_events_overlay.mp4"
    )

    # -----------------------------------
    # 1. Export ball coordinates
    # -----------------------------------

    run_command([
        "python",
        "court/export_ball_csv.py",
        "--video_path",
        video_path,
        "--tracknet_model",
        tracknet_model,
        "--output_csv",
        ball_csv
    ])

    # -----------------------------------
    # 2. Detect hits / bounces / in-out
    # -----------------------------------

    run_command([
        "python",
        "court/check_bounces_3.py",
        "--video_path",
        video_path,
        "--csv_path",
        ball_csv,
        "--yolo_model",
        yolo_model,
        "--match_type",
        match_type,
        "--player_margin",
        str(player_margin),
        "--min_angle_change",
        str(min_angle_change),
        "--min_gap_frames",
        str(min_gap_frames)
    ])

    # -----------------------------------
    # 3. Overlay events onto video
    # -----------------------------------

    run_command([
        "python",
        "court/overlay_events.py",
        "--video_path",
        video_path,
        "--events_csv",
        events_csv,
        "--output_path",
        overlay_video
    ])

    print("\nPipeline complete.")
    print(f"Ball coordinates: {ball_csv}")
    print(f"Events CSV: {events_csv}")
    print(f"Annotated video: {overlay_video}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run complete tennis tracking pipeline"
    )

    parser.add_argument(
        "--video_path",
        required=True
    )

    parser.add_argument(
        "--tracknet_model",
        required=True
    )

    parser.add_argument(
        "--yolo_model",
        required=True
    )

    parser.add_argument(
        "--output_dir",
        default="output-videos"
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
        tracknet_model=args.tracknet_model,
        yolo_model=args.yolo_model,
        output_dir=args.output_dir,
        match_type=args.match_type,
        player_margin=args.player_margin,
        min_angle_change=args.min_angle_change,
        min_gap_frames=args.min_gap_frames
    )
