"""Typography and image crops for diagnostic figures."""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

PAPER, INK, MUTED, RULE = "#faf9f4", "#173c36", "#475e56", "#c9d2c5"
DARK = "#18362f"


def fonts(font_path=None):
    candidates = [
        font_path, Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            regular = str(path)
            break
    else:
        raise ValueError("Supply --font with a Chinese TrueType or OpenType font")
    default_bold = Path(regular).with_name("msyhbd.ttc")
    bold = str(default_bold) if default_bold.exists() else regular
    return {role: ImageFont.truetype(bold if weight else regular, size) for role, size, weight in
            [("title", 44, True), ("section", 26, True), ("body", 22, False),
             ("small", 19, False), ("strong", 20, True), ("label", 18, True)]}


def source_panel(canvas, frame, analysis_size, destination, crop=None):
    """Crop in analysis coordinates, resample native RGB, return image-to-page transform."""
    size = np.array(analysis_size, dtype=float)
    native = np.array(frame.size, dtype=float)
    if not np.allclose(native / size, (native / size)[0], atol=.002):
        raise ValueError("Source video and result differ in aspect ratio or orientation")
    width, height = destination[2]-destination[0], destination[3]-destination[1]
    if crop is None:
        crop = np.array([0., 0., *size])
    crop = np.array(crop, dtype=float)
    scale = np.array([width, height]) / (crop[2:] - crop[:2])
    box = tuple(crop * np.tile(native / size, 2))
    panel = frame.resize((width, height), Image.Resampling.LANCZOS, box=box)
    canvas.paste(panel, destination[:2])

    def on_page(p):
        # An analysis-space pixel center is half a pixel from its left/top edge.
        return tuple(np.asarray(destination[:2]) + (np.asarray(p) + .5 - crop[:2]) * scale)
    return on_page


def local_window(center, size, span, aspect=1):
    """Choose a local crop while keeping every sample inside the source image."""
    width = min(span, size[0], size[1] * aspect)
    extent = np.array([width, width / aspect])
    start = np.clip(np.asarray(center) + .5 - extent / 2, 0, np.asarray(size) - extent)
    return [*start, *(start + extent)]
