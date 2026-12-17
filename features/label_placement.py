"""Place labels in fractions of a parcel's 2D bounding box."""

import cv2
import numpy as np

from .helpers import label_angle_on_parcel


def _parcel_frame(points):
    """Build the parcel coordinate system from its long and short sides."""
    next_corners = np.concatenate((points[1:], points[:1]), axis=0)
    edges = next_corners - points
    edge_lengths = np.linalg.norm(edges, axis=1)
    longest_length = edge_lengths.max()
    directions = []
    for edge, length in zip(edges, edge_lengths):
        if not np.isclose(length, longest_length, rtol=1e-6):
            continue
        direction = edge / length
        x, y = direction
        if x < -1e-8 or (abs(x) <= 1e-8 and y < 0):
            direction = -direction
        directions.append(direction)

    u_axis = max(directions, key=lambda axis: (round(float(axis[0]), 8), round(float(axis[1]), 8)))
    v_axis = np.array([-u_axis[1], u_axis[0]])
    axes = np.column_stack((u_axis, v_axis))
    corners_along_axes = points @ axes
    origin_on_axes = corners_along_axes.min(axis=0)
    side_lengths = corners_along_axes.max(axis=0) - origin_on_axes
    return axes, origin_on_axes, side_lengths


def _parcel_coordinates(pixel_points, frame):
    axes, origin_on_axes, side_lengths = frame
    return (pixel_points @ axes - origin_on_axes) / side_lengths


def _to_cloud_pixels(points_image, mapping):
    points = np.asarray(points_image, dtype=np.float64)
    return np.stack([(points[..., 0] - mapping.col_offset) / mapping.col_stride,
                     (points[..., 1] - mapping.row_offset) / mapping.row_stride], axis=-1)


def _angle_2d(label, frame, mapping):
    """Label long edge relative to the parcel's long axis in the 2D cloud grid, folded to [-90, 90)."""
    corners = getattr(label, "corners_px", None)
    if corners is None:
        return None
    corners = _to_cloud_pixels(np.asarray(corners).reshape(4, 2), mapping)
    edge = corners[1] - corners[0]  # corners are ordered so p0->p1 is the long side
    u_axis, v_axis = frame[0].T
    angle = float(np.degrees(np.arctan2(edge @ v_axis, edge @ u_axis)))
    return round((angle + 90.0) % 180.0 - 90.0, 1)


def label_placement_on_parcel(label, parcel, mapping):
    """Return the label centre as [u, v] fractions and its 2D angle relative to the parcel."""
    parcel_box = cv2.boxPoints(cv2.minAreaRect(parcel.contour)).astype(np.float64)
    frame = _parcel_frame(parcel_box)
    center_uv = _parcel_coordinates(_to_cloud_pixels(label.center_px, mapping), frame).tolist()
    angle = _angle_2d(label, frame, mapping)
    if angle is None:
        angle = label_angle_on_parcel(label, parcel)  # 3D conveyor-relative fallback
    return {"center_uv": center_uv, "angle_deg": angle}
