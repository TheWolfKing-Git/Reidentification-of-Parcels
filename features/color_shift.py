import numpy as np
from zivid.experimental.calibration import estimate_intrinsics

DEFAULT_COLOR_DELAY_S = 0.09

#finder bælte normal vektoren i camera frame
def conveyor_direction_in_camera_frame(camera_to_conveyor):
    belt_normal = camera_to_conveyor[2, :3]
    image_down = np.array([0.0, 1.0, 0.0])
    direction = image_down - np.dot(image_down, belt_normal) * belt_normal
    return direction / np.linalg.norm(direction)

#tror den får pixelsne i den der "ideal kamera" med 0,1 whatever settings, så man kan rykke rundt på det uden at bekymre sig om distortion
def project(points, intrinsics):
    matrix = intrinsics.camera_matrix
    distortion = intrinsics.distortion
    x = points[:, 0] / points[:, 2]
    y = points[:, 1] / points[:, 2]
    r2 = x * x + y * y
    radial = 1 + distortion.k1 * r2 + distortion.k2 * r2**2 + distortion.k3 * r2**3
    x_distorted = x * radial + 2 * distortion.p1 * x * y + distortion.p2 * (r2 + 2 * x * x)
    y_distorted = y * radial + distortion.p1 * (r2 + 2 * y * y) + 2 * distortion.p2 * x * y
    return matrix.fx * x_distorted + matrix.cx, matrix.fy * y_distorted + matrix.cy

#bilinear sampling, så man kan få farven på et punkt der ikke er præcis på en pixel
def sample_bilinear(image, u, v):
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    u1 = np.minimum(u0 + 1, image.shape[1] - 1)
    v1 = np.minimum(v0 + 1, image.shape[0] - 1)
    wu = (u - u0)[:, None]
    wv = (v - v0)[:, None]
    top = image[v0, u0] * (1 - wu) + image[v0, u1] * wu
    bottom = image[v1, u0] * (1 - wu) + image[v1, u1] * wu
    return np.rint(top * (1 - wv) + bottom * wv).astype(np.uint8)
