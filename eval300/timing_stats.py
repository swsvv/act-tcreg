"""CPU control-loop timing per model in the 300-trial evaluation (report, Section 2.5).

Reads the LeRobot rollout logs in results/logs/ and the block order in results/key/schedule.json,
and summarizes the per-episode "Cadence" lines for each model:
  - loop rate (Hz) against the 30 Hz target
  - mean work time per tick (ms)
  - slowest tick per episode (ms). With n_action_steps=100 the policy computes a new action chunk
    every 100 ticks, and that tick is the slowest one, so this is the chunk inference time
    (plus one loop step) as it happened on the robot
  - ticks over the 33.3 ms budget

Standard library only:  python eval300/timing_stats.py
"""

import json
import re
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
CADENCE = re.compile(
    r"Cadence \(episode \d+\): ([\d.]+) Hz.*?(\d+)/(\d+) ticks over the [\d.]+ ms budget "
    r"\(work mean ([\d.]+) ms, worst ([\d.]+) ms\)"
)
NAMES = {"A": "ACT", "R": "ACT + VCReg", "C": "ACT + TCReg"}


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    s = sorted(values)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


def main() -> None:
    order = json.loads((RESULTS / "key" / "schedule.json").read_text())["order"]
    stats = {m: {"hz": [], "work": [], "worst": [], "over": 0, "ticks": 0} for m in NAMES}
    for log in sorted((RESULTS / "logs").glob("b*_s*.log")):
        block = int(re.match(r"b(\d+)_", log.name).group(1))
        s = stats[order[block - 1]]
        for m in CADENCE.finditer(log.read_text()):
            s["hz"].append(float(m[1]))
            s["over"] += int(m[2])
            s["ticks"] += int(m[3])
            s["work"].append(float(m[4]))
            s["worst"].append(float(m[5]))

    print("Per-model control loop on CPU (i7-1165G7, sync inference, n_action_steps=100)")
    print(
        f"{'model':<12} {'episodes':>8} {'loop Hz (median)':>16} {'work mean ms':>12} "
        f"{'slowest tick ms: median':>23} {'p95':>6} {'max':>6} {'ticks > 33.3 ms':>16}"
    )
    for key, name in NAMES.items():
        s = stats[key]
        w = s["worst"]
        print(
            f"{name:<12} {len(w):>8} {statistics.median(s['hz']):>16.2f} {statistics.mean(s['work']):>12.1f} "
            f"{statistics.median(w):>23.1f} {percentile(w, 0.95):>6.1f} {max(w):>6.1f} "
            f"{100 * s['over'] / s['ticks']:>15.2f}%"
        )


if __name__ == "__main__":
    main()
