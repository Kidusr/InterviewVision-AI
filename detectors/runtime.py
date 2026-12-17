"""Model downloads, landmarker creation and camera geometry.

Coordinates follow MediaPipe's metric face-geometry space: the camera is at the origin,
x points to image right, y to image up, and the camera looks along -z, so points in front
of it have z < 0. Units are centimetres. A direction towards the camera plane (d_z > 0) is
described by
    yaw   = atan2(d_x, d_z)                 positive towards image right
    pitch = atan2(d_y, hypot(d_x, d_z))     positive upwards
"""

import logging
import math
import os
import shutil
import tempfile
import urllib.request
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


def ensure_model(path: str, url: str, auto_download: bool = True) -> str:
    """Return `path`, downloading the model file first if it is missing."""
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    if not auto_download:
        raise FileNotFoundError(
            f"Model file not found: {path}\nDownload it from {url} " f"or enable auto_download_models in config.py."
        )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger.info(f"Downloading model {os.path.basename(path)} ...")
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            shutil.copyfileobj(resp, out)
        os.replace(tmp_path, path)
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError(f"Could not download {url}: {e}\n" f"Download it manually and place it at {path}.") from e
    logger.info(f"Saved model to {path}")
    return path


def create_landmarker(factory, options_cls, model_path: str, use_gpu: bool, name: str, **kwargs):
    """Create a MediaPipe landmarker, on the GPU if requested and available, else the CPU.

    Returns the landmarker and the name of the delegate used.
    """
    from mediapipe.tasks.python import BaseOptions

    delegates = [("GPU", BaseOptions.Delegate.GPU)] if use_gpu else []
    delegates.append(("CPU", BaseOptions.Delegate.CPU))
    last_err = None
    for label, delegate in delegates:
        try:
            opts = options_cls(base_options=BaseOptions(model_asset_path=model_path, delegate=delegate), **kwargs)
            return factory.create_from_options(opts), label
        except Exception as e:  # pragma: no cover - depends on the machine
            logger.warning(f"{name}: {label} delegate unavailable: {e}")
            last_err = e
    raise RuntimeError(f"Could not create {name}: {last_err}")


def focal_length_px(image_height: int, vertical_fov_deg: float) -> float:
    """Return the pinhole focal length in pixels for a vertical field of view."""
    return (image_height / 2.0) / math.tan(math.radians(vertical_fov_deg) / 2.0)


def direction_to_angles(d: np.ndarray) -> Tuple[float, float]:
    """Return (yaw, pitch) in degrees for a direction vector."""
    yaw = math.degrees(math.atan2(d[0], d[2]))
    pitch = math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))
    return yaw, pitch


def angles_to_direction(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Return the unit vector for (yaw, pitch) in degrees; the inverse of direction_to_angles."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array([math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p)])


def pixel_ray(px: float, py: float, width: int, height: int, focal_px: float) -> np.ndarray:
    """Return the unit vector from the camera through pixel (px, py), into the scene."""
    v = np.array([(px - width / 2.0) / focal_px, -(py - height / 2.0) / focal_px, -1.0])
    return v / np.linalg.norm(v)


def camera_rotation_towards(forward: np.ndarray) -> np.ndarray:
    """Return the rotation of a virtual camera whose optical axis (-z) points along `forward`.

    Image-up is kept as close to world-up as possible. Used to map measurements made on a
    crop back into the real camera frame.
    """
    f = forward / np.linalg.norm(forward)
    right = np.cross(f, np.array([0.0, 1.0, 0.0]))
    n = np.linalg.norm(right)
    if n < 1e-6:  # straight up or down; any right vector will do
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / n
    up = np.cross(right, f)
    return np.column_stack([right, up, -f])


def wrap_angle_deg(a: float) -> float:
    """Wrap an angle to (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a
