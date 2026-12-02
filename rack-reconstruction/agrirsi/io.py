from pathlib import Path

import cv2
import numpy as np


def open_video(path):
    cap = cv2.VideoCapture(str(Path(path)), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def read_rgb(cap, frame_index=None, long_side=960):
    rotation = deferred_rotation(cap)
    if frame_index is not None:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index)):
            raise ValueError(f"Cannot seek to frame {frame_index}")
    ret, frame = cap.read()
    if not ret:
        return None
    return prepare_rgb(frame, long_side, rotation)


def deferred_rotation(cap):
    """Rotate after downsampling to avoid transposing the full-resolution frame."""
    rotation = round(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    if rotation and cap.get(cv2.CAP_PROP_ORIENTATION_AUTO):
        if not cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0):
            return 0
    return rotation


def prepare_rgb(bgr, long_side, rotation=0):
    height, width = bgr.shape[:2]
    scale = min(long_side / max(width, height), 1.0)
    if scale < 1:
        bgr = cv2.resize(bgr, (round(width * scale), round(height * scale)),
                         interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rotations = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(rgb, rotations[rotation]) if rotation in rotations else rgb


def estimated_intrinsics(width, height, long_axis_fov_deg):
    if not 10 < long_axis_fov_deg < 170:
        raise ValueError("Long-axis field of view must be between 10 and 170 degrees")
    f = max(width, height) / (2 * np.tan(np.deg2rad(long_axis_fov_deg) / 2))
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]])


def save_rgb(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Failed to write {path}")
