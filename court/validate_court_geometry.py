import cv2
import numpy as np

from evaluate_court_model import LANDMARKS


def validate_geometry(H, inliers, image_shape):

    height, width = image_shape[:2]

    if H is None or not np.isfinite(H).all():
        return False, "Invalid homography"

    if len(inliers) < 4:
        return False, "Insufficient landmarks"

    # Only examine the region supported
    # by accepted landmarks.

    points = np.array([
        LANDMARKS[name]
        for name in inliers
    ], dtype=np.float32)

    hull = cv2.convexHull(points)

    if cv2.contourArea(hull) < 1.0:
        return False, "Insufficient spatial coverage"

    corners = hull.reshape(-1, 2)

    homogeneous = np.column_stack([
        corners,
        np.ones(len(corners))
    ])

    projected = (H @ homogeneous.T).T

    depths = projected[:, 2]

    if np.any(np.abs(depths) < 1e-9):
        return False, "Invalid projection depth"

    if not (
        np.all(depths > 0)
        or np.all(depths < 0)
    ):
        return False, "Supported region crosses horizon"

    pixels = projected[:, :2] / depths[:, None]

    if not np.isfinite(pixels).all():
        return False, "Invalid projection"

    polygon = pixels.astype(np.float32)

    if not cv2.isContourConvex(polygon):
        return False, "Nonconvex supported region"

    area = cv2.contourArea(polygon)

    if area < 100:
        return False, "Collapsed supported region"

    if area > width * height * 2:
        return False, "Excessive supported area"

    return True, "Valid local geometry"
