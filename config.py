"""Tunable settings for the classical apple/orange detector."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HSVRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


# OpenCV hue is in [0, 179]. Apple masks combine red (hue wraps around) and
# green. Orange starts above the red range to reduce class overlap.
APPLE_HSV_RANGES = (
    HSVRange((0, 45, 35), (7, 255, 255)),
    HSVRange((170, 40, 35), (179, 255, 255)),
    HSVRange((25, 35, 30), (88, 255, 255)),
)
ORANGE_HSV_RANGES = (HSVRange((8, 55, 45), (29, 255, 255)),)

BLUR_KERNEL = 5
MORPH_KERNEL = 5
MORPH_OPEN_ITERATIONS = 1
MORPH_CLOSE_ITERATIONS = 2

# The area floor also scales with image size, so small and large photos both
# get a sensible noise filter.
MIN_CONTOUR_AREA = 650.0
MIN_AREA_IMAGE_FRACTION = 0.00015
MIN_PERIMETER = 70.0
MIN_CIRCULARITY = 0.30
MIN_SOLIDITY = 0.68
MIN_ASPECT_RATIO = 0.52
MAX_ASPECT_RATIO = 1.85

# Gradient-based circle proposals are a classical geometric cue. They help
# recover complete fruit outlines when surface colors fragment a mask.
HOUGH_PARAM1 = 80
HOUGH_PARAM2 = 20
HOUGH_MIN_RADIUS_FRACTION = 0.075
HOUGH_MAX_RADIUS_FRACTION = 0.17
HOUGH_MIN_CENTER_DISTANCE_FRACTION = 0.07
MIN_FRUIT_COLOR_SUPPORT = 0.20
RED_APPLE_MAX_HUE = 15
GREEN_APPLE_MIN_HUE = 30
GREEN_APPLE_MAX_HUE = 88
ORANGE_MIN_HUE = 16
ORANGE_MAX_HUE = 29

# Distance-transform foreground seeds split touching fruit when distinct
# lobes are present. Lower values split more aggressively.
WATERSHED_SEED_FRACTION = 0.48
MIN_WATERSHED_SEED_DISTANCE = 8.0

BOX_THICKNESS = 3
FONT_SCALE = 0.75
