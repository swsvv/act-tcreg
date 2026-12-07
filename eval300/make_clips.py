"""Cut README video clips of single evaluation trials from the recorded rollout datasets.

For each trial ID (T001..T300, see results/key/trial_ids.json) the top and wrist camera videos of that episode
are cut and placed side by side, written as an MP4 (for GitHub user-attachments) and a GIF (for inline loops).

Run on the machine that holds the rollout datasets (EVAL300_ROOT, default ~/repo/eval/eval300), inside the
LeRobot environment used for the evaluation, with ffmpeg installed:

    python eval300/make_clips.py T009 T024 T225 --out ~/clips
    python eval300/make_clips.py T009 --gif-width 480 --gif-fps 10
    python eval300/make_clips.py T009 --cams top        # one camera only -> T009_top.mp4, T009_top.gif
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("EVAL300_ROOT", Path.home() / "repo/eval/eval300"))
CAMS = {"top": "observation.images.top", "wrist": "observation.images.wrist"}
DEFAULT_CAMS = ["top", "wrist"]


def episode_span(root: Path, ep: int, key: str) -> tuple[Path, float, float]:
    """Video file and start/end time of one episode for one camera."""
    meta = LeRobotDatasetMetadata("local/x", root=root)
    row = meta.episodes[ep]
    path = root / meta.get_video_file_path(ep, key)
    return path, float(row[f"videos/{key}/from_timestamp"]), float(row[f"videos/{key}/to_timestamp"])


def cut(tid: str, ids: dict, out: Path, cams: list[str], height: int, gif_width: int, gif_fps: int) -> None:
    """Write <tid>.mp4 (cameras side by side, real time) and <tid>.gif; a non-default camera set adds a suffix."""
    block, seg, ep, position = ids[tid]
    root = ROOT / "data" / f"rollout_abl_{block}_s{seg}"
    inputs, spans = [], []
    for cam in cams:
        path, t0, t1 = episode_span(root, int(ep), CAMS[cam])
        inputs += ["-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(path)]
        spans.append(t1 - t0)
    name = tid if cams == DEFAULT_CAMS else f"{tid}_{'_'.join(cams)}"
    mp4 = out / f"{name}.mp4"
    scaled = "".join(f"[{i}:v]scale=-2:{height}[c{i}];" for i in range(len(cams)))
    if len(cams) == 1:
        stack = f"[0:v]scale=-2:{height}[v]"
    else:
        labels = "".join(f"[c{i}]" for i in range(len(cams)))
        stack = f"{scaled}{labels}hstack=inputs={len(cams)}[v]"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            stack,
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(mp4),
        ],
        check=True,
    )
    gif = out / f"{name}.gif"
    palette = (
        f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", palette, str(gif)], check=True
    )
    mb = gif.stat().st_size / 1e6
    print(
        f"{tid}: {block} seg {seg} episode {ep} {position}, {max(spans):.1f} s -> {mp4.name}, {gif.name} ({mb:.1f} MB)"
    )


def main() -> None:
    """Parse trial IDs and write one clip pair per trial."""
    p = argparse.ArgumentParser()
    p.add_argument("trials", nargs="+", help="trial IDs such as T009")
    p.add_argument("--out", type=Path, default=Path("clips"))
    p.add_argument(
        "--cams",
        default=",".join(DEFAULT_CAMS),
        help="comma-separated cameras, left to right: top, wrist or top,wrist (default)",
    )
    p.add_argument("--height", type=int, default=360, help="height of each camera in the MP4")
    p.add_argument("--gif-width", type=int, default=480, help="width of the whole GIF (all cameras)")
    p.add_argument("--gif-fps", type=int, default=10)
    a = p.parse_args()
    cams = [c.strip() for c in a.cams.split(",") if c.strip()]
    unknown = [c for c in cams if c not in CAMS]
    if not cams or unknown:
        p.error(f"--cams takes {', '.join(CAMS)}; got {a.cams!r}")
    key_file = ROOT / "key" / "trial_ids.json"
    ids = json.loads((key_file if key_file.exists() else HERE / "results/key/trial_ids.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    for tid in a.trials:
        cut(tid, ids, a.out, cams, a.height, a.gif_width, a.gif_fps)


if __name__ == "__main__":
    main()
