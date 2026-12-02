"""Draw a rack overview and native-image crops for every identified fruit stem."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .io import open_video, read_rgb
from .picking_overview import DARK, INK, MUTED, PAPER, RULE, fonts, local_window, source_panel


STATUS = {
    "triangulated": ("三维已定位", "#0c7162", "#76ffdd"),
    "triangulated_hidden": ("近景三维补测", "#72488a", "#eab1ff"),
    "estimated_hidden": ("近景三维估计", "#78511c", "#ffcc83"),
    "close_2d": ("近景二维观测", "#8b5105", "#ffbf50"),
    "visible_2d": ("二维可见", "#8b5105", "#ffbf50"),
    "occluded": ("果梗遮挡", "#4e6470", "#ecf3fb"),
}
HIDDEN_3D = {"triangulated_hidden", "estimated_hidden"}
CLOSE_VIEWS = HIDDEN_3D | {"close_2d"}


def _marker(draw, xy, status, radius=10):
    x, y = xy
    color = STATUS[status][2]
    if status in HIDDEN_3D or status == "triangulated":
        sides = 4 if status == "triangulated" else 6
        shape = [(x+radius*math.sin(i*2*math.pi/sides), y-radius*math.cos(i*2*math.pi/sides))
                 for i in range(sides)]
        shape.append(shape[0])
        draw.line(shape, fill=DARK, width=5, joint="curve")
        draw.line(shape, fill=color, width=2, joint="curve")
    else:
        box = (x-radius, y-radius, x+radius, y+radius)
        draw.ellipse(box, outline=DARK, width=5)
        draw.ellipse(box, outline=color, width=2)


def _shoulder_brackets(draw, xy, center, shoulder=None):
    # A box outlines a search area. No pixel in it is claimed to be a cut point.
    x, y = shoulder if shoulder is not None else (center[0], center[1]-14)
    left, top = xy((x-12, y-9))
    right, bottom = xy((x+12, y+9))
    length = min((right-left)*.25, (bottom-top)*.45)
    for u, v, du, dv in [(left, top, 1, 1), (left, bottom, 1, -1),
                         (right, top, -1, 1), (right, bottom, -1, -1)]:
        corner = [(u+du*length, v), (u, v), (u, v+dv*length)]
        draw.line(corner, fill=DARK, width=5)
        draw.line(corner, fill=STATUS["occluded"][2], width=2)
    return ((left+right)/2, top)


def _lines(draw, string, font, width):
    """Wrap Chinese and Latin text using its actual glyph widths."""
    lines, current = [], ""
    for char in string:
        if current and (char == "\n" or draw.textlength(current+char, font=font) > width):
            lines.append(current)
            current = ""
        if char != "\n":
            current += char
    if current:
        lines.append(current)
    return lines


def _overview_ids(draw, fruits, transform, box, font):
    xy = np.array([transform(f["center_px"]) for f in fruits])
    labels = []
    for i, fruit in enumerate(fruits):
        u, v = xy[i]
        stem = (fruit["reference_projection_px"] if fruit["status"] in HIDDEN_3D
                else fruit.get("stem_px"))
        if stem is not None:
            endpoint = transform(stem)
            _marker(draw, endpoint, fruit["status"], radius=6)
        else:
            endpoint = _shoulder_brackets(draw, transform, fruit["center_px"], fruit.get("shoulder_px"))
        width = math.ceil(draw.textlength(fruit["id"], font=font))+12
        height = 26
        best = None
        for distance in (31, 50, 73, 91):
            for dx, dy in [(-1, -.5), (1, -.5), (-1, .45), (1, .45), (0, -1), (0, 1)]:
                x = int(np.clip(u+dx*distance-width/2, box[0]+2, box[2]-width-2))
                y = int(np.clip(v+dy*distance-height/2, box[1]+2, box[3]-height-2))
                overlap = sum(max(0, min(x+width+3, r)-max(x-3, l)) *
                              max(0, min(y+height+3, b)-max(y-3, t)) for l,t,r,b in labels)
                over_fruit = np.count_nonzero((xy[:, 0] > x-9) & (xy[:, 0] < x+width+9) &
                                              (xy[:, 1] > y-12) & (xy[:, 1] < y+height+12))
                ex, ey = endpoint
                anchor = (int(np.clip(ex, x, x+width)), int(np.clip(ey, y, y+height)))
                cost = overlap*5 + over_fruit*200 + math.dist(anchor, endpoint)
                if best is None or cost < best[0]:
                    best = (cost, x, y, anchor)
        _, x, y, anchor = best
        labels.append((x, y, x+width, y+height))
        draw.line([anchor, endpoint], fill=DARK, width=3)
        draw.line([anchor, endpoint], fill="#ffffff", width=1)
        draw.rounded_rectangle((x, y, x+width, y+height), radius=4, fill=DARK)
        draw.text((x+6, y+height/2), fruit["id"], font=font, fill="#ffffff", anchor="lm")


def render_stem_figure(video, report, destination):
    """Render the annotated full frame and one crop per entry in report['fruits']."""
    fruits = report["fruits"]
    size = np.asarray(report["image_size_wh"])
    if not fruits or size.shape != (2,) or min(size) <= 0:
        raise ValueError("A nonempty fruit list and a valid analysis image size are required")
    for fruit in fruits:
        if fruit["status"] not in STATUS:
            raise ValueError(f"Unknown stem status: {fruit['status']}")
        if (fruit["stem_px"] is None) != (fruit["status"] in CLOSE_VIEWS | {"occluded"}):
            raise ValueError(f"Stem pixel and status disagree for {fruit['id']}")
        if fruit["status"] in CLOSE_VIEWS:
            fields = ["detail_stem_px", "detail_center_px"]
            if fruit["status"] in HIDDEN_3D:
                fields.append("reference_projection_px")
            for field in fields:
                value = np.asarray(fruit.get(field), dtype=float)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError(f"{fruit['id']} needs a valid {field} for the close-up")
            if not isinstance(fruit.get("detail_frame"), int) or fruit["detail_frame"] < 0:
                raise ValueError(f"{fruit['id']} needs a valid close-up frame")
    reference = report["reference_frame"]
    frame_indices = {reference} | {fruit["detail_frame"] for fruit in fruits
                                   if fruit["status"] in CLOSE_VIEWS}
    frames = {}
    cap = open_video(video)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        for index in sorted(frame_indices):
            rgb = read_rgb(cap, index, long_side=8192)
            if rgb is None:
                raise ValueError(f"Video frame {index} could not be decoded")
            frames[index] = Image.fromarray(rgb)
    finally:
        cap.release()
    frame = frames[reference]
    f = fonts()
    width, margin, over_width = 1630, 42, 486
    grid_left, title_y = 562, 146
    col_gap, tile_width = 22, (width - margin - grid_left - 22)//2
    photo_y, photo_h, cap_pad = 51, 165, 13
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    captions = [_lines(probe, str(fruit.get("label", "")), f["small"], tile_width)
                for fruit in fruits]
    rows = math.ceil(len(fruits)/2)
    heights = [photo_y + photo_h + cap_pad + max(1, *(len(l) for l in captions[2*i:2*i+2]))*26 + 20
               for i in range(rows)]
    over_height = round(over_width * size[1]/size[0])
    legend_y = title_y + 45 + over_height + 25
    height = max(title_y+sum(heights)+24, legend_y + 190)
    page = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(page)
    d.text((margin, 30), "植架全景中的草莓果梗", font=f["title"], fill=INK, anchor="lt")
    d.text((margin, 96), f'{Path(video).name}   /   第 {reference} 帧 · {reference/fps:.2f} 秒   /   {len(fruits)} 颗果实',
           font=f["body"], fill=MUTED, anchor="lt")
    d.line((margin, 134, width-margin, 134), fill=RULE, width=2)
    d.text((margin, title_y+5), "全景索引", font=f["section"], fill=INK, anchor="lt")
    rect = (margin, title_y+45, margin+over_width, title_y+45+over_height)
    full_xy = source_panel(page, frame, size, rect)
    _overview_ids(d, fruits, full_xy, rect, f["label"])
    legend = [("triangulated", "菱形 · 连接段已三角化"),
              ("visible_2d", "圆环 · 仅有二维连接段像素"),
              ("occluded", "角框 · 遮挡处的果肩搜索范围")]
    for status in ("triangulated_hidden","estimated_hidden"):
        if any(fruit["status"] == status for fruit in fruits):
            legend.insert(1, (status, "六边形 · 近景位置投回全景"))
    for j, (status, label) in enumerate(legend):
        y = legend_y + j*38
        if status == "occluded":
            _shoulder_brackets(d, lambda p: p, (margin+14, y+21), (margin+14,y+7))
        else:
            _marker(d, (margin+14, y+8), status)
        d.text((margin+39,y), label, font=f["small"], fill=INK, anchor="lt")
    row_y = title_y
    for i, fruit in enumerate(fruits):
        row, col = divmod(i, 2)
        x, y = grid_left+col*(tile_width+col_gap), row_y
        status = fruit["status"]
        using_detail = status in CLOSE_VIEWS
        center = np.array(fruit["detail_center_px"] if using_detail else fruit["center_px"], dtype=float)
        stem = fruit["detail_stem_px"] if using_detail else fruit["stem_px"]
        tile_frame = fruit["detail_frame"] if using_detail else reference
        analysis_size = np.asarray(fruit.get("detail_image_size_wh", size)) if using_detail else size
        shoulder = fruit.get("shoulder_px")
        focus = np.array(stem if stem is not None else shoulder if shoulder is not None
                         else [center[0], center[1]-14], dtype=float)
        tile_aspect = tile_width/photo_h
        span_y = max(65, abs(focus[1]-center[1])+48, (abs(focus[0]-center[0])+48)/tile_aspect)
        crop = local_window((center+focus)*.5, analysis_size, span_y*tile_aspect, tile_aspect)
        name, ink, _ = STATUS[status]
        d.text((x, y+9), fruit["id"], font=f["section"], fill=INK, anchor="lt")
        d.text((x+78, y+13), name, font=f["strong"], fill=ink, anchor="lt")
        if using_detail:
            d.text((x+tile_width, y+13), f"近景 · 第 {tile_frame} 帧",
                   font=f["small"], fill=MUTED, anchor="rt")
        tile_rect = (x, y+photo_y, x+tile_width, y+photo_y+photo_h)
        tile_xy = source_panel(page, frames[tile_frame], analysis_size, tile_rect, crop)
        if stem is None:
            _shoulder_brackets(d, tile_xy, center, fruit.get("shoulder_px"))
        else:
            _marker(d, tile_xy(stem), "triangulated" if status in HIDDEN_3D else status)
        for line_idx, line in enumerate(captions[i]):
            d.text((x, tile_rect[3]+cap_pad+26*line_idx), line,
                   font=f["small"], fill=MUTED, anchor="lt")
        if col or i == len(fruits)-1:
            row_y += heights[row]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    page.save(destination, quality=94, subsampling=0, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    render_stem_figure(args.video, json.loads(args.report.read_text(encoding="utf-8")), args.destination)
