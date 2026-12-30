"""Measure label and barcode orientation from the model's OBB pixel corners."""
import numpy as np

from .helpers import box_points


def long_axis(points):
    """Angle of the longest OBB edge in image coordinates (degrees)."""
    corners = box_points(points)
    # Pair the corners in order, including the edge from the last to the first.
    next_corners = np.concatenate((corners[1:], corners[:1]), axis=0)
    edges = next_corners - corners
    edge_lengths = np.linalg.norm(edges, axis=1)

    dx, dy = edges[edge_lengths.argmax()]
    angle_radians = np.arctan2(dy, dx)
    return np.degrees(angle_radians)


def relative_angle(parcel_points, object_points):
    """Clockwise angle in degrees from the parcel's long side to the sticker's long side."""
    parcel_angle = long_axis(parcel_points)
    object_angle = long_axis(object_points)
    difference = object_angle - parcel_angle

    # An edge at 160 degrees has the same axis as one at -20 degrees.
    # Shift the interval to start at zero, wrap every 180 degrees, then shift back.
    signed_angle = (difference + 90) % 180 - 90
    return float(signed_angle)
