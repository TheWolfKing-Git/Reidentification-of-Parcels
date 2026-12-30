import os

import numpy as np
import cv2
zivid_bin = r"C:\Program Files\Zivid\bin"
if os.path.exists(zivid_bin):
    os.add_dll_directory(zivid_bin)
import zivid
from zivid.experimental.calibration import estimate_intrinsics

def getBoundingCube(parcelContour, depthMap, frameForIntrinsics, distanceToConveyorInmm):
    boundingBox = cv2.minAreaRect(parcelContour)
    dimension1, dimension2 = boundingBox[1]

    intrinsics = estimate_intrinsics(frameForIntrinsics)
    matrix = intrinsics.camera_matrix

    # Calculate maximum height
    mask = np.zeros(depthMap.shape, dtype=np.uint8)
    cv2.drawContours(mask, [parcelContour], -1, 1, thickness=cv2.FILLED)

    heights = depthMap[(mask == 1) & np.isfinite(depthMap)]
    dimension3 = float(np.max(heights))
    meanHeight = float(np.median(heights))

    # Convert pixel dimensions to mm
    dimension1 *= (distanceToConveyorInmm-meanHeight) / matrix.fx
    dimension2 *= (distanceToConveyorInmm-meanHeight) / matrix.fy

    dimensions = sorted([dimension1, dimension2, dimension3], reverse=True)

    return dimensions
