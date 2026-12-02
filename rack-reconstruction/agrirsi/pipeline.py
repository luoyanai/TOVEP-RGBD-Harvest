"""Create the two-view rack map used by the demonstration."""
import json
from pathlib import Path

import numpy as np

from .io import read_rgb, save_rgb
from .scene import export_scene, reconstruct_pair
from .stereo import densify


def write_json(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)
    path.write_text(json.dumps(value, default=convert, indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def reconstruct_overview(cap, reference, fps, start, stop, K, long_side, output):
    """An independently reconstructed wide view, in its own two-camera frame."""
    a = read_rgb(cap, reference, long_side)
    best = None
    for seconds in (.45, -.45, .85, -.85, .25, -.25):
        partner = reference + round(seconds * fps)
        if not start <= partner < stop or partner == reference:
            continue
        b = read_rgb(cap, partner, long_side)
        scene = reconstruct_pair(a, b, K)
        if not scene["ok"]:
            continue
        surface = densify(a, b, scene)
        count = surface.get("point_count", len(scene["points"]))
        if best is None or count > best[0]:
            best = (count, partner, scene, surface)
        if surface["ok"] and count >= 25000:
            break
    if best is None:
        return dict(ok=False, reference_frame=reference, reason="no validated overview pair")
    _, partner, scene, surface = best
    destination = output / "rack_overview"
    destination.mkdir()
    save_rgb(destination / "reference.jpg", a)
    export_scene(destination, scene, frame_a_rgb=a)
    return dict(ok=True, reference_frame=reference, partner_frame=partner,
                geometry=scene["stats"], surface=surface, directory=destination.name,
                coordinate_frame="separate local map with its own unit baseline")
