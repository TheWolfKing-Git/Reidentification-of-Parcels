"""Label placement and orientation on a parcel, ported from legacy label_placement and label_orientation.

Both boxes are four corners in 2D image pixels, as the legacy YOLO OBBs were.
"""

import cv2
import numpy as np


def parcel_frame(points):
    """Build the parcel's coordinate system from its long and short sides."""
    # Pair A, B, C, D with B, C, D, A to include the edge from D back to A.
    next_corners = np.concatenate((points[1:], points[:1]), axis=0)
    edges = next_corners - points
    edge_lengths = np.linalg.norm(edges, axis=1)
    longest_length = edge_lengths.max()

    # Find the longest edges. Opposite edges describe the same axis.
    directions = []
    for edge, length in zip(edges, edge_lengths):
        if not np.isclose(length, longest_length, rtol=1e-6):
            continue
        direction = edge / length
        x, y = direction
        if x < -1e-8 or (abs(x) <= 1e-8 and y < 0):
            direction = -direction
        directions.append(direction)

    # Point u to the right (down if vertical). On a square, prefer the more horizontal axis.
    u_axis = max(directions, key=lambda axis: (round(float(axis[0]), 8), round(float(axis[1]), 8)))
    # Turning the u direction 90 degrees gives the short side direction.
    v_axis = np.array([-u_axis[1], u_axis[0]])
    axes = np.column_stack((u_axis, v_axis))

    corners_along_axes = points @ axes
    origin_on_axes = corners_along_axes.min(axis=0)
    side_lengths = corners_along_axes.max(axis=0) - origin_on_axes
    return axes, origin_on_axes, side_lengths


def _parcel_coordinates(pixel_points, frame):
    """Express pixel positions as fractions of the long and short sides."""
    axes, origin_on_axes, side_lengths = frame
    return (pixel_points @ axes - origin_on_axes) / side_lengths


def position_on_parcel(parcel_points, object_points):
    """Return the centre of one label as [u, v] within a parcel OBB."""
    frame = parcel_frame(parcel_points)
    centre_px = object_points.mean(axis=0)
    return _parcel_coordinates(centre_px, frame).tolist()


def centre_inside(parcel_points, object_points, edge_tolerance=1e-8):
    """True when the label centre lies inside the parcel OBB (legacy rule: between 0 and 1 on both axes)."""
    parcel_points = np.asarray(parcel_points, dtype=np.float64).reshape(4, 2)
    object_points = np.asarray(object_points, dtype=np.float64).reshape(-1, 2)
    return all(-edge_tolerance <= value <= 1 + edge_tolerance
               for value in position_on_parcel(parcel_points, object_points))


def long_axis(points):
    """Angle of the longest OBB edge in image coordinates (degrees)."""
    next_corners = np.concatenate((points[1:], points[:1]), axis=0)
    edges = next_corners - points
    dx, dy = edges[np.linalg.norm(edges, axis=1).argmax()]
    return np.degrees(np.arctan2(dy, dx))


def relative_angle(parcel_points, object_points):
    """Angle from the parcel's long side to the label's long side, in [-90, 90); positive is clockwise."""
    difference = long_axis(object_points) - long_axis(parcel_points)
    return float((difference + 90) % 180 - 90)


def parcel_box_in_image(parcel, mapping):
    """Parcel minimum-area rectangle in image pixels; stands in for the legacy YOLO parcel OBB."""
    contour = parcel.contour.reshape(-1, 2).astype(np.float32)
    image_points = np.column_stack((contour[:, 0] * mapping.col_stride + mapping.col_offset,
                                    contour[:, 1] * mapping.row_stride + mapping.row_offset)).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(image_points)).astype(np.float64)


def label_placement_on_parcel(label, parcel, mapping, parcel_box=None):
    """Return the label centre as [u, v] fractions and its angle relative to the parcel.

    ``parcel_box`` (four image-pixel corners, e.g. the YOLO parcel OBB) replaces the fitted outline rectangle.
    """
    parcel_points = (parcel_box_in_image(parcel, mapping) if parcel_box is None
                     else np.asarray(parcel_box, dtype=np.float64).reshape(4, 2))
    label_points = np.asarray(label.corners_px, dtype=np.float64).reshape(4, 2)
    return {"center_uv": position_on_parcel(parcel_points, label_points),
            "angle_deg": relative_angle(parcel_points, label_points)}