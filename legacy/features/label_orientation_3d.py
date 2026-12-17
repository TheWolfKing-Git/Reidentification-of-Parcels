"""Retired 3D label orientation in conveyor coordinates."""

import numpy as np


def measure_label_orientation(label, corners_uv, to_xyz, plane):
    long_axis = to_xyz(corners_uv[1]) - to_xyz(corners_uv[0])
    direction = long_axis @ plane.rotation.T
    label.orientation_deg = (float(np.degrees(np.arctan2(direction[1], direction[0]))) + 90.0) % 180.0 - 90.0
