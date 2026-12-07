"""Figure of the five start positions (P1..P5) of the eraser task, made from evaluation frames.

Takes the first top-camera frame of the first five episodes of one rollout dataset (by default block b01,
segment 1, whose slots 0-4 visit P1..P5 in order), builds the per-pixel median of the five frames as an empty
background, then pastes each frame's eraser into it and labels it. The result is a composite: the five erasers
never lay on the table together.

Run on the machine that holds the rollout datasets (EVAL300_ROOT, default ~/repo/eval/eval300), inside the
LeRobot environment used for the evaluation, with ffmpeg installed:

    python eval300/make_positions_figure.py
    python eval300/make_positions_figure.py --block b02 --out /tmp/positions.png
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("EVAL300_ROOT", Path.home() / "repo/eval/eval300"))
KEY = "observation.images.top"
LEFT_LABELS = (2, 3)  # P2 and P3 lie close together, so their labels go to the left of the eraser


def first_frames(root: Path, tmp: Path) -> list[np.ndarray]:
    """First top-camera frame (RGB, int16) of episodes 0-4."""
    meta = LeRobotDatasetMetadata("local/x", root=root)
    frames = []
    for ep in range(5):
        row = meta.episodes[ep]
        t0 = float(row[f"videos/{KEY}/from_timestamp"])
        png = tmp / f"ep{ep}.png"
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{t0 + 0.05:.3f}"]
        cmd += ["-i", str(root / meta.get_video_file_path(ep, KEY)), "-frames:v", "1", str(png)]
        subprocess.run(cmd, check=True)
        frames.append(np.asarray(Image.open(png).convert("RGB")).astype(np.int16))
    return frames


def eraser_mask(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Mask around the eraser: its blue sleeve, away from the purple arm, where the frame differs from the background."""
    r, g, b = frame[..., 0], frame[..., 1], frame[..., 2]
    blue = (b - r > 50) & (b - g > 20) & (np.abs(frame - background).max(axis=2) > 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))  # same neighbourhood as scipy.ndimage defaults
    arm = cv2.dilate(((b - g > 40) & (r - g > 20)).astype(np.uint8), kernel, iterations=12) > 0
    blue = cv2.morphologyEx((blue & ~arm).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blue, connectivity=4)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = np.where((areas > 100) & (areas < 800), areas, 0)  # eraser-sized blobs only
    if n < 2 or areas.max() == 0:
        raise RuntimeError("no eraser found")
    sleeve = (labels == int(np.argmax(areas)) + 1).astype(np.uint8)
    return cv2.dilate(sleeve, kernel, iterations=14) > 0


def main() -> None:
    """Write the labelled composite."""
    p = argparse.ArgumentParser()
    p.add_argument("--block", default="b01")
    p.add_argument("--seg", type=int, default=1)
    p.add_argument("--out", type=Path, default=HERE.parent / "figures" / "act-tc-start-positions.png")
    a = p.parse_args()
    root = ROOT / "data" / f"rollout_abl_{a.block}_s{a.seg}"
    with tempfile.TemporaryDirectory() as tmp:
        frames = first_frames(root, Path(tmp))
    background = np.median(np.stack(frames), axis=0).astype(np.int16)
    out = background.copy()
    centers = []
    for frame in frames:
        mask = eraser_mask(frame, background)
        out[mask] = frame[mask]
        ys, xs = np.nonzero(mask)
        centers.append((xs.mean(), ys.mean()))
    img = Image.fromarray(out.astype(np.uint8))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for i, (cx, cy) in enumerate(centers, 1):
        tx, ty = (cx - 72, cy - 12) if i in LEFT_LABELS else (cx - 14, cy - 42)
        draw.rounded_rectangle([tx - 4, ty - 2, tx + 32, ty + 24], 5, fill=(255, 255, 255))
        draw.text((tx, ty), f"P{i}", fill=(26, 26, 26), font=font)
        print(f"P{i}: eraser at ({cx:.0f}, {cy:.0f})")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
