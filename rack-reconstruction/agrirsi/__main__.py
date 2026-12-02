"""Command-line entry points for the strawberry rack demonstration."""
import argparse
from pathlib import Path
import sys

import cv2

from .io import estimated_intrinsics, open_video, read_rgb
from .pipeline import reconstruct_overview, write_json


def reconstruct(video, at, long_side, fov, output):
    capture = open_video(video)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        reference = round(at * fps)
        if fps <= 0 or not 0 <= reference < frame_count:
            raise ValueError("The requested overview time must be within the recording")
        rgb = read_rgb(capture, reference, long_side)
        if rgb is None:
            raise ValueError(f"Could not read reference frame {reference}")
        height, width = rgb.shape[:2]
        K = estimated_intrinsics(width, height, fov)
        output.mkdir(parents=True, exist_ok=True)
        overview = reconstruct_overview(capture, reference, fps, 0, frame_count, K, long_side, output)
    finally:
        capture.release()
    write_json(output / "result.json", {
        "video": Path(video).name,
        "fps": fps,
        "image_size_wh": [width, height],
        "assumed_long_axis_fov_deg": fov,
        "overview": overview,
    })
    if not overview["ok"]:
        raise ValueError(overview["reason"])
    print(f"Reconstructed frames {overview['reference_frame']} and {overview['partner_frame']} in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    rack = commands.add_parser("reconstruct", help="reconstruct the rack from an RGB video")
    rack.add_argument("video", type=Path)
    rack.add_argument("--at", type=float, default=3.0, help="time of the overview in seconds")
    rack.add_argument("--long-side", type=int, default=960)
    rack.add_argument("--fov", type=float, default=65.0, help="assumed field of view along the longer image side")
    rack.add_argument("--output", type=Path, default=Path("results"))
    stems = commands.add_parser("rack-stems", help="triangulate the reviewed connections in the demonstration")
    stems.add_argument("video", type=Path)
    stems.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    if args.action == "reconstruct":
        reconstruct(args.video, args.at, args.long_side, args.fov, args.output)
    else:
        from .stems import infer_stems
        infer_stems(args.video, args.results, args.results / "rack_stems")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        sys.exit(str(error))
