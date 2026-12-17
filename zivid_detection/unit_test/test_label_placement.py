from types import SimpleNamespace
import unittest

import cv2
import numpy as np

import _feature_path
from features.label_placement import label_placement_on_parcel
from label_features import PixelMapping


def _parcel(width=200, height=100):
    contour = np.array([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]], dtype=np.int32)
    return SimpleNamespace(contour=contour)


class LabelPlacementTests(unittest.TestCase):
    def test_legacy_fractions_and_relative_angle_from_image_corners(self):
        label = SimpleNamespace(corners_px=cv2.boxPoints(((50.0, 25.0), (40.0, 10.0), 15.0)))

        pose = label_placement_on_parcel(label, _parcel(), PixelMapping())

        np.testing.assert_allclose(pose["center_uv"], [0.25, 0.25], atol=1e-6)
        self.assertAlmostEqual(pose["angle_deg"], 15.0, places=4)

    def test_parcel_outline_is_mapped_to_image_pixels(self):
        label = SimpleNamespace(corners_px=cv2.boxPoints(((103.0, 51.0), (40.0, 10.0), 0.0)))
        mapping = PixelMapping(row_stride=2, col_stride=2, row_offset=0.5, col_offset=0.5)

        pose = label_placement_on_parcel(label, _parcel(), mapping)

        np.testing.assert_allclose(pose["center_uv"], [0.25625, 0.2525], atol=1e-6)
        self.assertAlmostEqual(pose["angle_deg"], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()