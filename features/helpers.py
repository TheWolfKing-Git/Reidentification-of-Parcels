"""Shared geometry and colour helpers for parcel features."""

import numpy as np


def _quad_sides(quad):
    return float(np.linalg.norm(quad[1] - quad[0])), float(np.linalg.norm(quad[2] - quad[1]))
