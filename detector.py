"""Apple and orange detection using OpenCV color and contour analysis only."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

import config


class ImageInputError(ValueError):
    """Raised when an input cannot be decoded as a color image."""


@dataclass
class Detection:
    label: str
    bbox: tuple[int, int, int, int]
    area: float
    perimeter: float
    circularity: float
    solidity: float

    def to_dict(self) -> dict:
        result = asdict(self)
        result["bbox"] = list(self.bbox)
        return result


def load_image(image_path: str | Path) -> np.ndarray:
    """Load a BGR image from disk, raising a clear error for invalid input."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ImageInputError(f"Could not read an image from: {image_path}")
    return image


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded JPG/PNG bytes into a validated BGR image."""
    if not image_bytes:
        raise ImageInputError("The uploaded file is empty.")
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ImageInputError("The uploaded file is not a readable JPG or PNG image.")
    return image


def _range_mask(hsv: np.ndarray, ranges: Iterable[config.HSVRange]) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for color_range in ranges:
        part = cv2.inRange(
            hsv,
            np.array(color_range.lower, dtype=np.uint8),
            np.array(color_range.upper, dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask, part)
    return mask


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    kernel_size = max(3, int(config.MORPH_KERNEL) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=config.MORPH_OPEN_ITERATIONS,
    )
    return cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=config.MORPH_CLOSE_ITERATIONS,
    )


def _watershed_regions(component: np.ndarray, bgr: np.ndarray) -> list[np.ndarray]:
    """Split a touching binary component from distance-transform seed lobes."""
    distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
    peak = float(distance.max())
    if peak < config.MIN_WATERSHED_SEED_DISTANCE:
        return []

    seed_mask = np.uint8(distance >= max(config.MIN_WATERSHED_SEED_DISTANCE,
                                         peak * config.WATERSHED_SEED_FRACTION))
    seed_count, seed_labels = cv2.connectedComponents(seed_mask, connectivity=8)
    if seed_count <= 2:  # background plus one foreground seed
        return []

    sure_background = cv2.dilate(
        component,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=2,
    )
    markers = np.zeros(component.shape, dtype=np.int32)
    markers[sure_background == 0] = 1
    markers[seed_labels > 0] = seed_labels[seed_labels > 0] + 1
    cv2.watershed(bgr.copy(), markers)

    regions = []
    for label_id in range(2, seed_count + 1):
        region = np.uint8(markers == label_id) * 255
        if cv2.countNonZero(region):
            regions.append(region)
    return regions


def _candidate_contours(mask: np.ndarray, bgr: np.ndarray) -> list[np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    contours: list[np.ndarray] = []
    for component_id in range(1, count):
        x, y, width, height, _ = stats[component_id]
        component = np.uint8(labels[y : y + height, x : x + width] == component_id) * 255
        regions = _watershed_regions(component, bgr[y : y + height, x : x + width])
        if not regions:
            regions = [component]
        for region in regions:
            found, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Restore full-image coordinates for each local crop contour.
            for contour in found:
                contour = contour.copy()
                contour[:, 0, 0] += x
                contour[:, 0, 1] += y
                contours.append(contour)
    return contours


def _shape_detection(contour: np.ndarray, label: str, min_area: float) -> Detection | None:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if area < min_area or perimeter < config.MIN_PERIMETER:
        return None
    circularity = float(4.0 * np.pi * area / (perimeter * perimeter)) if perimeter else 0.0
    x, y, width, height = cv2.boundingRect(contour)
    if width == 0 or height == 0:
        return None
    aspect = width / float(height)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area else 0.0
    if (
        circularity < config.MIN_CIRCULARITY
        or solidity < config.MIN_SOLIDITY
        or not config.MIN_ASPECT_RATIO <= aspect <= config.MAX_ASPECT_RATIO
    ):
        return None
    return Detection(label, (int(x), int(y), int(width), int(height)), area,
                     perimeter, circularity, solidity)


def _hough_detections(image: np.ndarray, hsv: np.ndarray, min_area: float) -> list[Detection]:
    """Propose near-circular fruit with Hough gradients and verify color support."""
    height, width = image.shape[:2]
    short_side = min(height, width)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        cv2.medianBlur(gray, 7),
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(12, round(short_side * config.HOUGH_MIN_CENTER_DISTANCE_FRACTION)),
        param1=config.HOUGH_PARAM1,
        param2=config.HOUGH_PARAM2,
        minRadius=max(8, round(short_side * config.HOUGH_MIN_RADIUS_FRACTION)),
        maxRadius=max(10, round(short_side * config.HOUGH_MAX_RADIUS_FRACTION)),
    )
    if circles is None:
        return []

    hue, saturation, value = cv2.split(hsv)
    detections = []
    for center_x, center_y, radius in np.round(circles[0]).astype(int):
        if radius < 2:
            continue
        x0, x1 = max(0, center_x - radius), min(width, center_x + radius + 1)
        y0, y1 = max(0, center_y - radius), min(height, center_y + radius + 1)
        local_y, local_x = np.ogrid[y0:y1, x0:x1]
        radial = (local_x - center_x) ** 2 + (local_y - center_y) ** 2
        # Sample most of the fruit interior, excluding the uncertain outer
        # rim where adjacent objects and shadows can bias the class vote.
        inside = radial <= (radius * 0.82) ** 2
        local_hue = hue[y0:y1, x0:x1]
        local_saturation = saturation[y0:y1, x0:x1]
        local_value = value[y0:y1, x0:x1]
        valid = inside & (local_saturation >= 35) & (local_value >= 35)
        support = np.count_nonzero(valid) / max(1, np.count_nonzero(inside))
        if support < config.MIN_FRUIT_COLOR_SUPPORT:
            continue

        red_apple = ((local_hue <= config.RED_APPLE_MAX_HUE) | (local_hue >= 170)) & valid
        green_apple = (
            (local_hue >= config.GREEN_APPLE_MIN_HUE)
            & (local_hue <= config.GREEN_APPLE_MAX_HUE)
            & valid
        )
        orange = (
            (local_hue >= config.ORANGE_MIN_HUE)
            & (local_hue <= config.ORANGE_MAX_HUE)
            & valid
        )
        label = "Apple" if np.count_nonzero(red_apple) + np.count_nonzero(green_apple) > np.count_nonzero(orange) else "Orange"

        angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        contour = np.array(
            [[center_x + radius * np.cos(a), center_y + radius * np.sin(a)] for a in angles],
            dtype=np.int32,
        ).reshape(-1, 1, 2)
        detection = _shape_detection(contour, label, min_area)
        if detection is not None:
            detections.append(detection)
    return detections


def _intersection_over_union(a: Detection, b: Detection) -> float:
    ax, ay, aw, ah = a.bbox
    bx, by, bw, bh = b.bbox
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def _remove_duplicates(detections: list[Detection]) -> list[Detection]:
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda item: item.area, reverse=True):
        if any(
            candidate.label == other.label and _intersection_over_union(candidate, other) > 0.25
            for other in kept
        ):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda item: (item.bbox[1], item.bbox[0]))


def detect_objects(image: np.ndarray) -> dict:
    """Detect fruit and return masks, annotations, per-object geometry and counts."""
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ImageInputError("Expected a decoded 3-channel color image.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    blur_size = max(3, int(config.BLUR_KERNEL) | 1)
    denoised = cv2.GaussianBlur(image, (blur_size, blur_size), 0)
    hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    apple_mask = _clean_mask(_range_mask(hsv, config.APPLE_HSV_RANGES))
    orange_mask = _clean_mask(_range_mask(hsv, config.ORANGE_HSV_RANGES))

    min_area = max(config.MIN_CONTOUR_AREA, image.shape[0] * image.shape[1] * config.MIN_AREA_IMAGE_FRACTION)
    contour_detections = []
    for label, mask in (("Apple", apple_mask), ("Orange", orange_mask)):
        for contour in _candidate_contours(mask, image):
            detection = _shape_detection(contour, label, min_area)
            if detection is not None:
                contour_detections.append(detection)
    circle_detections = _hough_detections(image, hsv, min_area)
    # Hough circles recover whole fruit where hue variations break their color
    # mask into patches; retain contour detections as the fallback for fruit
    # shapes that are not sufficiently circular.
    detections = circle_detections if len(circle_detections) >= 2 else contour_detections
    detections = _remove_duplicates(detections)

    annotated = image.copy()
    colors = {"Apple": (40, 190, 40), "Orange": (0, 145, 255)}
    for item in detections:
        x, y, width, height = item.bbox
        color = colors[item.label]
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, config.BOX_THICKNESS)
        text_y = max(25, y - 8)
        cv2.putText(annotated, item.label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    config.FONT_SCALE, color, 2, cv2.LINE_AA)

    apple_count = sum(item.label == "Apple" for item in detections)
    orange_count = sum(item.label == "Orange" for item in detections)
    return {
        "annotated_image": annotated,
        "apple_mask": apple_mask,
        "orange_mask": orange_mask,
        "detections": [item.to_dict() for item in detections],
        "apple_count": apple_count,
        "orange_count": orange_count,
        "total_count": apple_count + orange_count,
    }
