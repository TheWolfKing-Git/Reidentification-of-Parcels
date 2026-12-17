"""Label and barcode orientation in image pixels."""

import numpy as np


def _quad_angle_deg(quad):
    dx, dy = quad[1] - quad[0]
    angle = float(np.degrees(np.arctan2(dy, dx)))
    return (angle + 90.0) % 180.0 - 90.0
