"""Average parcel and label colours in the OpenCV 8-bit Lab encoding."""
import cv2
import numpy as np

from ..helpers import measure


def contour(points):
    """Make an OpenCV contour from image-pixel vertices in boundary order."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("A contour needs at least three finite (x, y) points.")
    return np.rint(points).astype(np.int32).reshape(-1, 1, 2)


def sticker_contour(points):
    # getParcelColor truncates fractional sticker coordinates before filling.
    return cv2.convexHull(contour(np.trunc(points)))


def _filled_mask(image_shape, boundaries):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    for boundary in boundaries:
        cv2.drawContours(mask, [boundary], -1, 1, cv2.FILLED)
    return mask


def _to_lab8(image):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR image with three channels.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)


def average_lab(image, boundary, excluded=()):
    """Return the Lab8 mean of one region after masking the supplied sticker polygons."""
    lab_image = _to_lab8(image)
    excluded_mask = _filled_mask(image.shape, map(sticker_contour, excluded))
    return measure(lab_image, contour(boundary), excluded_mask)['mean_lab']
