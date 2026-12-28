"""The sky dome: a pixel's ray, turned by the camera, finds its place on the video."""
import math

import cv2
import numpy as np

from core.blender import camera
from core.video.blender_layer import SkyDome, euler_xyz


def _video(path, w=36, h=64, n=4):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for i in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[: h // 2] = (0, 0, 255)          # top half red (BGR)
        img[h // 2:] = (255, 0, 0)           # bottom half blue
        out.write(img)
    out.release()


def test_euler_matches_look_at():
    # a camera looking along +Y from the origin: its -Z turned onto +Y
    rot = euler_xyz(*camera.look_at((0, 0, 0), (0, 5, 0)))
    assert np.allclose(rot @ [0, 0, -1], [0, 1, 0], atol=1e-9)


def test_dome_horizon_and_sky(tmp_path):
    path = tmp_path / "sky.mp4"
    _video(path)
    level = list(camera.look_at((0, 0, 0), (0, 5, 0)))
    up = list(camera.look_at((0, 0, 0), (0, 5, 5 * math.tan(math.radians(40)))))
    motion = {"start": 0, "channels": [
        {"object": "Cam", "path": "rotation_euler", "index": i, "values": [level[i], up[i]]} for i in range(3)]}
    sky = SkyDome({"file": str(path), "around": 4, "bottom": 0, "top": 80, "lens": 50, "sensor": 36},
                  40, 60, 1.0, "Cam", motion)
    a = sky.frame_at(0.0)                    # level: the middle row is the horizon, the dome's bottom
    assert a.shape == (60, 40, 3)
    assert a[52, 20, 2] > 150                # below the horizon: the picture's bottom edge (blue)
    b = sky.frame_at(1.0)                    # tilted 40 degrees up: the middle is half way up (red above)
    assert b[5, 20, 0] > 150
