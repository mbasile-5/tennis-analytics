import os
import csv
import cv2
import torch
import argparse
import numpy as np

from tqdm import tqdm
from itertools import groupby
from scipy.spatial import distance

from tracknet_model import BallTrackerNet


def postprocess(mask):
    mask = mask.reshape(360, 640)
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return None, None

    return int(np.mean(xs)), int(np.mean(ys))


def infer_tracknet(frames, model, device):
    height = 360
    width = 640

    dists = [-1, -1]
    ball_track = [(None, None), (None, None)]

    print("Running TrackNet ball detection...")

    for num in tqdm(range(2, len(frames))):
        img = cv2.resize(frames[num], (width, height))
        img_prev = cv2.resize(frames[num - 1], (width, height))
        img_preprev = cv2.resize(frames[num - 2], (width, height))

        imgs = np.concatenate([img, img_prev, img_preprev], axis=2)
        imgs = imgs.astype(np.float32) / 255.0
        imgs = np.transpose(imgs, (2, 0, 1))

        inp = torch.from_numpy(imgs).float().unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(inp, testing=True)
            out = out.argmax(dim=1).cpu().numpy()

        x_pred, y_pred = postprocess(out)
        ball_track.append((x_pred, y_pred))

        if ball_track[-1][0] is not None and ball_track[-2][0] is not None:
            dist = distance.euclidean(ball_track[-1], ball_track[-2])
        else:
            dist = -1

        dists.append(dist)

    return ball_track, dists


def remove_outliers(ball_track, dists, max_dist=100):
    outliers = np.where(np.array(dists) > max_dist)[0]

    for i in outliers:
        if i + 1 < len(dists) and (dists[i + 1] > max_dist or dists[i + 1] == -1):
            ball_track[i] = (None, None)
        elif i > 0 and dists[i - 1] == -1:
            ball_track[i - 1] = (None, None)

    return ball_track


def split_track(ball_track, max_gap=4, max_dist_gap=80, min_track=5):
    list_det = [0 if p[0] is not None else 1 for p in ball_track]
    groups = [(k, sum(1 for _ in g)) for k, g in groupby(list_det)]

    cursor = 0
    min_value = 0
    result = []

    for i, (k, l) in enumerate(groups):
        if (k == 1) and (0 < i < len(groups) - 1):
            dist = distance.euclidean(ball_track[cursor - 1], ball_track[cursor + l])

            if (l >= max_gap) or (dist / l > max_dist_gap):
                if cursor - min_value > min_track:
                    result.append([min_value, cursor])

                min_value = cursor + l - 1

        cursor += l

    if len(list_det) - min_value > min_track:
        result.append([min_value, len(list_det)])

    return result


def interpolation(coords):
    def nan_helper(arr):
        return np.isnan(arr), lambda z: z.nonzero()[0]

    x = np.array([c[0] if c[0] is not None else np.nan for c in coords], dtype=float)
    y = np.array([c[1] if c[1] is not None else np.nan for c in coords], dtype=float)

    nans_x, idx = nan_helper(x)
    if np.any(~nans_x):
        x[nans_x] = np.interp(idx(nans_x), idx(~nans_x), x[~nans_x])

    nans_y, idy = nan_helper(y)
    if np.any(~nans_y):
        y[nans_y] = np.interp(idy(nans_y), idy(~nans_y), y[~nans_y])

    return list(zip(x, y))


def read_video(path_video):
    cap = cv2.VideoCapture(path_video)
    fps = cap.get(cv2.CAP_PROP_FPS)

    frames = []
    print("Loading video frames...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    print(f"Loaded {len(frames)} frames at {fps:.2f} FPS")

    return frames, fps


def run_export(video_path, tracknet_model_path, output_csv, enable_interpolation=True):
    device = torch.device("cpu")

    print("Loading TrackNet model...")
    model = BallTrackerNet().to(device)
    state = torch.load(tracknet_model_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()

    frames, fps = read_video(video_path)
    if len(frames) == 0:
        raise ValueError("No frames were loaded from the video.")

    frame_h, frame_w = frames[0].shape[:2]

    ball_track, dists = infer_tracknet(frames, model, device)
    ball_track = remove_outliers(ball_track, dists)

    if enable_interpolation:
        print("Interpolating ball trajectory...")
        segments = split_track(ball_track)
        for start, end in segments:
            sub = interpolation(ball_track[start:end])
            ball_track[start:end] = sub

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame",
            "time_sec",
            "ball_x_640",
            "ball_y_360",
            "ball_x_img",
            "ball_y_img"
        ])

        for frame_num, (x, y) in enumerate(ball_track):
            time_sec = frame_num / fps if fps else ""

            if x is None or y is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(y, float) and np.isnan(y)):
                writer.writerow([frame_num, time_sec, "", "", "", ""])
            else:
                x_640 = float(x)
                y_360 = float(y)

                x_img = x_640 * frame_w / 640.0
                y_img = y_360 * frame_h / 360.0

                writer.writerow([
                    frame_num,
                    time_sec,
                    x_640,
                    y_360,
                    x_img,
                    y_img
                ])

    print(f"CSV saved to: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export TrackNet ball coordinates to CSV")
    parser.add_argument("--video_path", type=str, required=True, help="Input video path")
    parser.add_argument("--tracknet_model", type=str, required=True, help="TrackNet model path")
    parser.add_argument("--output_csv", type=str, default="output-videos/ball_coordinates.csv", help="Output CSV path")
    parser.add_argument("--no_interpolation", action="store_true", help="Disable interpolation")

    args = parser.parse_args()

    run_export(
        video_path=args.video_path,
        tracknet_model_path=args.tracknet_model,
        output_csv=args.output_csv,
        enable_interpolation=not args.no_interpolation
    )
