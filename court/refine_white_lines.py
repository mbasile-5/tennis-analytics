import cv2
import numpy as np


# Detect bright, relatively unsaturated pixels.
# White court markings should satisfy both conditions.

def white_line_mask(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 165]),
        np.array([180, 85, 255])
    )

    return mask


# Find the intersection of two infinite lines.

def line_intersection(line1, line2):

    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2

    p = np.array([x1, y1], dtype=float)
    q = np.array([x3, y3], dtype=float)

    r = np.array([x2 - x1, y2 - y1], dtype=float)
    s = np.array([x4 - x3, y4 - y3], dtype=float)

    denominator = r[0] * s[1] - r[1] * s[0]

    if abs(denominator) < 1e-6:
        return None

    difference = q - p

    t = (
        difference[0] * s[1]
        - difference[1] * s[0]
    ) / denominator

    return p + t * r


# Calculate the angle between two line segments.

def angle_between_lines(line1, line2):

    v1 = np.array([
        line1[2] - line1[0],
        line1[3] - line1[1]
    ], dtype=float)

    v2 = np.array([
        line2[2] - line2[0],
        line2[3] - line2[1]
    ], dtype=float)

    length1 = np.linalg.norm(v1)
    length2 = np.linalg.norm(v2)

    if length1 == 0 or length2 == 0:
        return 0

    cosine = abs(
        np.dot(v1, v2) / (length1 * length2)
    )

    cosine = np.clip(cosine, 0, 1)

    return np.degrees(np.arccos(cosine))


# Distance between a point and a line segment.

def distance_to_segment(point, line):

    start = np.array(line[:2], dtype=float)
    end = np.array(line[2:], dtype=float)

    direction = end - start

    denominator = np.dot(direction, direction)

    if denominator == 0:
        return np.linalg.norm(point - start)

    t = np.dot(
        point - start,
        direction
    ) / denominator

    t = np.clip(t, 0, 1)

    closest = start + t * direction

    return np.linalg.norm(point - closest)


# Search around one predicted landmark.

def refine_point(
    mask,
    point,
    radius=65,
    max_shift=35
):

    height, width = mask.shape

    x, y = point

    x1 = max(0, int(x - radius))
    y1 = max(0, int(y - radius))

    x2 = min(width, int(x + radius))
    y2 = min(height, int(y + radius))

    region = mask[y1:y2, x1:x2]

    if region.size == 0:
        return point.copy(), False

    edges = cv2.Canny(
        region,
        50,
        150
    )

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=15,
        minLineLength=18,
        maxLineGap=12
    )

    if lines is None or len(lines) < 2:
        return point.copy(), False

    lines = lines.reshape(-1, 4)

    # Convert local coordinates back to
    # original image coordinates.

    lines = lines.astype(float)

    lines[:, [0, 2]] += x1
    lines[:, [1, 3]] += y1

    # Keep the strongest nearby line segments.

    lines = sorted(
        lines,
        key=lambda line:
            np.hypot(
                line[2] - line[0],
                line[3] - line[1]
            ),
        reverse=True
    )[:25]

    candidates = []

    for i in range(len(lines)):

        for j in range(i + 1, len(lines)):

            first = lines[i]
            second = lines[j]

            angle = angle_between_lines(
                first,
                second
            )

            # Reject nearly parallel lines.
            # Court lines need not appear
            # perpendicular due to perspective.

            if angle < 15:
                continue

            intersection = line_intersection(
                first,
                second
            )

            if intersection is None:
                continue

            if not np.isfinite(intersection).all():
                continue

            shift = np.linalg.norm(
                intersection - point
            )

            if shift > max_shift:
                continue

            ix, iy = intersection

            if not (
                0 <= ix < width
                and 0 <= iy < height
            ):
                continue

            # Require the intersection to be near
            # the actual detected line segments.

            if distance_to_segment(
                intersection, first
            ) > 15:
                continue

            if distance_to_segment(
                intersection, second
            ) > 15:
                continue

            length1 = np.hypot(
                first[2] - first[0],
                first[3] - first[1]
            )

            length2 = np.hypot(
                second[2] - second[0],
                second[3] - second[1]
            )

            # Prefer nearby intersections supported
            # by longer detected lines.

            score = (
                shift
                - 0.05 * (length1 + length2)
            )

            candidates.append({
                "point": intersection,
                "score": score
            })

    if not candidates:
        return point.copy(), False

    best = min(
        candidates,
        key=lambda candidate: candidate["score"]
    )

    return best["point"], True


# Refine every predicted landmark.

def refine_predictions(
    image,
    predictions,
    radius=65,
    max_shift=35
):

    mask = white_line_mask(image)

    refined = {}

    for name, prediction in predictions.items():

        original = np.array(
            prediction["point"],
            dtype=float
        )

        # Baseline center marks are not ordinary
        # court-line intersections.
        # Leave these predictions unchanged.

        if "center_baseline" in name:

            point = original.copy()
            changed = False

        else:

            point, changed = refine_point(
                mask,
                original,
                radius,
                max_shift
            )

        refined[name] = {
            "point": point,
            "confidence": prediction["confidence"],
            "original_point": original,
            "refined": changed
        }

    return refined
