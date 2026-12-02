"""Train a calibrated rack model with the official standalone Brush 0.3.0 CLI.

Download the platform binary from github.com/ArthurBrussee/brush/releases/tag/v0.3.0.
Windows ZIP SHA-256 b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_dataset(root, work, manifest, initial_model=None):
    """Expose only the registered train and eval observations to Brush."""
    seed = initial_model or root / "seed.ply"
    shutil.copyfile(seed, work / "seed.ply")
    K = np.asarray(manifest["K"], dtype=float)
    width, height = manifest["image_size_wh"]
    camera = dict(fl_x=K[0, 0], fl_y=K[1, 1], cx=K[0, 2], cy=K[1, 2], w=width, h=height)
    paths = set()
    for split, filename in [("train", "transforms_train.json"), ("holdout", "transforms_test.json")]:
        frames = []
        for row in manifest["frames"]:
            if row["split"] != split:
                continue
            src = root / row["path"]
            if src in paths:
                raise ValueError(f"Repeated training/eval image: {src}")
            paths.add(src)
            dst = work / src.name
            shutil.copyfile(src, dst)
            # Nerfstudio encodes an OpenGL camera, while T_camera_rack uses an
            # OpenCV optical camera. Keep the PLY and world in the rack frame.
            transform = np.linalg.inv(row["T_camera_rack"]) @ np.diag([1., -1., -1., 1.])
            frames.append(dict(file_path=dst.name, transform_matrix=transform.tolist()))
        if not frames:
            raise ValueError(f"Empty {split} set")
        payload = dict(camera, frames=frames)
        if split == "train":
            payload["ply_file_path"] = "seed.ply"
        (work / filename).write_text(json.dumps(payload), encoding="utf-8")


def train(root, executable, work_root, steps=12000, max_resolution=1280, checkpoint=1500,
          initial_model=None, output=None):
    root, executable = Path(root).resolve(), Path(executable).resolve()
    work_root = Path(work_root).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="rack-", dir=work_root))
    inputs, models = work / "views", work / "models"
    inputs.mkdir()
    models.mkdir()
    manifest = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    output = Path(output).resolve() if output else root
    output.mkdir(parents=True, exist_ok=True)
    stage_dataset(root, inputs, manifest, initial_model)
    args = [str(executable), str(inputs), "--total-steps", str(steps), "--max-resolution",
            str(max_resolution), "--seed", "42", "--sh-degree", "1", "--max-splats", "300000",
            "--refine-every", "125", "--growth-stop-iter", str(int(steps*.78)),
            "--eval-every", str(checkpoint), "--eval-save-to-disk",
            "--export-every", str(checkpoint), "--export-path", str(models),
            "--export-name", "rack_{iter}.ply"]
    if initial_model:
        # Warm start all model tensors; optimizer moment estimates are fresh.
        # Use small rates from the first step to preserve learned leaf/fruit geometry.
        args += ["--lr-mean", "0.000004", "--lr-mean-end", "0.0000007",
                 "--lr-coeffs-dc", "0.0008", "--lr-opac", "0.004",
                 "--lr-scale", "0.004", "--lr-scale-end", "0.002", "--lr-rotation", "0.0005",
                 "--mean-noise-weight", "6"]
    log = output / "training.log"
    start = time.perf_counter()
    with log.open("wb") as log_stream:
        log_stream.write((json.dumps(dict(backend="Brush 0.3.0", args=args), ensure_ascii=True)+"\n").encode())
        log_stream.flush()
        subprocess.run(args, cwd=inputs, env={**os.environ, "RUST_LOG":
                       "warn,brush_cli=info,brush_process=info,brush_app=info"},
                       stdout=log_stream, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter()-start
    export_fit(root, inputs, models, args, steps, max_resolution, elapsed, output, bool(initial_model))


def export_fit(root, inputs, models, args, steps, max_resolution, elapsed, output, warm_start):
    """Validate a completed Brush fit and finalize its model and provenance."""
    log = output / "training.log"
    manifest = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    latest = max(models.glob("rack_*.ply"), key=lambda p:int(p.stem.split("_")[-1]))
    if int(latest.stem.split("_")[-1]) != steps:
        raise RuntimeError(f"No final {steps}-iteration model; newest export is {latest.name}")
    model = output / "scene-splats.ply"
    shutil.copyfile(latest, model)
    evaluations = [dict(step=int(i), psnr_db=float(p), ssim=float(s)) for i, p, s in
                   re.findall(r"Eval iter (\d+): PSNR ([\d.]+), ssim ([\d.]+)", log.read_text(errors="replace"))]
    summary = dict(backend="Brush v0.3.0", source="https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0",
                   steps=steps, seconds=elapsed, max_resolution=max_resolution,
                   parameters=args[2:], seed_cloud_sha256=digest(inputs / "seed.ply"),
                   input_manifest_sha256=digest(root/"dataset.json"), model_sha256=digest(model),
                   model_file=model.name, coordinate_frame=manifest["camera_convention"],
                   train_frames=[r["frame"] for r in manifest["frames"] if r["split"]=="train"],
                   holdout_frames=[r["frame"] for r in manifest["frames"] if r["split"]=="holdout"],
                   loss="0.8 L1 + 0.2 differentiable SSIM with Brush default scale/opacity regularization",
                   native_evaluation=evaluations, initial_model="trained_3dgs" if warm_start else "MVS_points",
                   fresh_optimizer_moments=True,
                   sh_degree=1, rotation="wxyz quaternion", opacity="logit", scale="log-axis radii")
    (output/"training.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print("Exported", model, "in", round(elapsed, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--brush", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path(".runtime/gaussian-training"))
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--resolution", type=int, default=1280)
    parser.add_argument("--checkpoint", type=int, default=1500)
    parser.add_argument("--initial-model", type=Path, help="warm start from an optimized Gaussian PLY")
    parser.add_argument("--output", type=Path, help="write candidate model and logs to this directory")
    options = parser.parse_args()
    train(options.data, options.brush, options.work, options.steps, options.resolution, options.checkpoint,
          options.initial_model, options.output)
