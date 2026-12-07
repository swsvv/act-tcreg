"""Blinded A / R / C real-robot evaluation: 30 blocks x 10 trials. English-language copy of eval300.py.

The logic is the same as eval300.py, which was the script run for the evaluation; only the messages are
translated, and `analyze` lists task success first and the comparisons in the order C-A, R-A, C-R.

Run from the repository root: python eval300/eval300_en.py <command>.
One block = one model, positions P1..P5 twice. Every round of 3 blocks holds A, R and C once in
random order. The order lives in <ROOT>/key/ and is never printed.
A trial is redone only for equipment or operator reasons, whatever its outcome looked like.

Only the file paths and command hints were adapted to this repository's layout. `sheets` imports an eraser detector
(`labels.blob`) from a probe helper that is not included here.

Commands: setup | next | practice | log | status | sheets | analyze
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("EVAL300_ROOT", Path.home() / "repo/eval/eval300"))
KEY, DATA, LOGS, MODELS, SHEETS = (ROOT / n for n in ("key", "data", "logs", "models", "sheets"))
JOURNAL = ROOT / "journal.csv"
JCOLS = ["time", "block", "seg", "slot", "position", "ds_episode", "status", "reason", "seconds"]
ROUNDS, TRIALS = 10, 10
REPOS = {
    "A": "swsvv/act_so101_eraser_basket_3090",
    "R": "swsvv/act_tc_so101_eraser_basket_R",
    "C": "swsvv/act_tc_so101_eraser_basket_C",
}
# Start pose of the second C evaluation (12/1), degrees (gripper 0-100).
POSE = {"shoulder_pan": -1, "shoulder_lift": -98, "elbow_flex": 96, "wrist_flex": 64, "wrist_roll": 4, "gripper": 1}
POSE_TOL = 6.0
POS_XY = {"P1": (199, 355), "P2": (210, 266), "P3": (212, 230), "P4": (302, 229), "P5": (397, 201)}


def pos(slot: int) -> str:
    return f"P{slot % 5 + 1}"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def plugin_sha() -> str:
    d = REPO / "lerobot_policy_act_tc/lerobot_policy_act_tc"
    return hashlib.sha256("".join(sha(p) for p in sorted(d.glob("*.py"))).encode()).hexdigest()


def load_key() -> dict:
    f = KEY / "schedule.json"
    if not f.exists():
        sys.exit("Run setup first: python eval300/eval300_en.py setup")
    return json.loads(f.read_text())


def read_journal() -> list[dict]:
    if not JOURNAL.exists():
        return []
    with JOURNAL.open() as f:
        return list(csv.DictReader(f))


def append_journal(rows: list[dict]) -> None:
    new = not JOURNAL.exists()
    with JOURNAL.open("a", newline="") as f:
        w = csv.DictWriter(f, JCOLS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- setup
def cmd_setup(_):
    from huggingface_hub import HfApi, snapshot_download

    if (KEY / "schedule.json").exists():
        sys.exit("Setup has already been done. The run order is not created again.")
    api = HfApi()
    if "050000" not in {t.name for t in api.list_repo_refs(REPOS["R"]).tags}:
        sys.exit("R has no 050000 tag on the Hub. Run again after training has finished.")
    for d in (KEY, DATA, LOGS, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    names = [f"m{secrets.token_hex(3)}" for _ in REPOS]
    models, cfg, train = {}, {}, {}
    for (label, repo), name in zip(REPOS.items(), names, strict=True):
        rev = api.model_info(repo).sha
        snapshot_download(
            repo,
            revision=rev,
            local_dir=MODELS / name,
            allow_patterns=["config.json", "train_config.json", "model.safetensors", "policy_*"],
        )
        cfg[label] = json.loads((MODELS / name / "config.json").read_text())
        train[label] = json.loads((MODELS / name / "train_config.json").read_text())
        models[label] = {
            "dir": name,
            "repo": repo,
            "revision": rev,
            "sha256": sha(MODELS / name / "model.safetensors"),
        }
    diff = sorted(k for k in cfg["C"] if cfg["R"].get(k) != cfg["C"][k] and k not in ("repo_id", "pretrained_path"))
    tdiff = [k for k in ("steps", "batch_size", "num_workers", "seed") if train["R"].get(k) != train["C"].get(k)]
    print("Config differences between R and C:", diff, "/ training setting differences:", tdiff or "none")
    if diff != ["lambda_tc"] or cfg["R"]["lambda_tc"] != 0 or "steps" in tdiff or "batch_size" in tdiff or "seed" in tdiff:
        sys.exit("R and C differ in more than lambda_tc. Stopping without creating the run order.")
    if len({c["n_action_steps"] for c in cfg.values()}) != 1:
        sys.exit("n_action_steps differs between models.")
    rng = random.Random(secrets.randbits(64))
    order = [label for _ in range(ROUNDS) for label in rng.sample(list(REPOS), len(REPOS))]
    key = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "order": order,
        "models": models,
        "plugin_sha256": plugin_sha(),
        "git_head": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "eval_script_sha256": sha(REPO / "cmd_eval_rollout.sh"),
    }
    f = KEY / "schedule.json"
    f.write_text(json.dumps(key, indent=1))
    KEY.chmod(0o700)
    f.chmod(0o400)
    (ROOT / "COMMITMENT.txt").write_text(f"schedule.json sha256 {sha(f)}\n{key['created']}\n")
    print(f"Setup done. {len(order)} blocks. Run order file sha256: {sha(f)[:16]}… (COMMITMENT.txt)")


# ---------------------------------------------------------------- log parsing
def parse_log(lines: list[tuple[float, str]], start_slot: int, exit_code: int | None) -> list[dict]:
    """Attempts of one segment. status: valid / discarded / interrupted."""
    out, cur = [], None

    def close(status, reason=""):
        nonlocal cur
        out.append({"k": cur["k"], "slot": start_slot + cur["k"], "status": status, "reason": reason,
                    "seconds": round(cur["end"] - cur["t"], 1) if cur["end"] else ""})
        cur = None

    sigint = False
    for t, line in lines:
        if m := re.search(r"Recording episode (\d+)", line):
            if cur:
                close("valid")
            cur = {"k": int(m[1]), "t": t, "end": None, "left": None, "cut": ""}
            continue
        if "[wrapper] SIGINT" in line:
            sigint = True
        if cur is None:
            continue
        if "Left arrow key" in line and cur["left"] is None:
            cur["left"] = "left_during_reset" if cur["end"] else f"left_at_{t - cur['t']:.0f}s"
        elif ("Escape key" in line or "[wrapper] SIGINT" in line) and not cur["end"]:
            cur["cut"] = "escape" if "Escape" in line else "sigint"
            cur["end"] = t
        elif "Reset the environment" in line and not cur["end"]:
            cur["end"] = t
        elif "Re-record episode" in line:
            close("discarded", cur["left"] or "left")
        elif ("Traceback" in line or "control loop ended" in line) and not cur["end"]:
            cur["end"] = t
            if exit_code != 0:
                cur["cut"] = "crash"
    if cur:
        if cur["left"]:
            close("discarded", cur["left"])
        elif cur["cut"]:
            close("interrupted", cur["cut"])
        elif exit_code == 0 or (cur["end"] and exit_code is not None):
            close("valid")
        else:
            close("interrupted", "sigint" if sigint else "unknown_exit")
    return out


def read_log(path: Path) -> list[tuple[float, str]]:
    rows = []
    for ln in path.read_text(errors="replace").splitlines():
        t, _, s = ln.partition(" ")
        try:
            rows.append((float(t), s))
        except ValueError:
            continue
    return rows


def log_name(block: str, seg: int) -> Path:
    return LOGS / f"{block}_s{seg}.log"


def finish_segment(block: str, seg: int, start_slot: int, exit_code: int | None) -> list[dict]:
    rows = []
    for a in parse_log(read_log(log_name(block, seg)), start_slot, exit_code):
        rows.append({"time": datetime.now().isoformat(timespec="seconds"), "block": block, "seg": seg,
                     "slot": a["slot"], "position": pos(a["slot"]), "ds_episode": a["k"],
                     "status": a["status"], "reason": a["reason"], "seconds": a["seconds"]})
    rows.append({"time": datetime.now().isoformat(timespec="seconds"), "block": block, "seg": seg, "slot": "",
                 "position": "", "ds_episode": "", "status": "segment_end", "reason": f"exit={exit_code}", "seconds": ""})
    append_journal(rows)
    return rows


def recover() -> None:
    """A segment whose wrapper died leaves a .start file but no segment_end row."""
    done = {(r["block"], r["seg"]) for r in read_journal() if r["status"] == "segment_end"}
    for f in sorted(LOGS.glob("*.start")):
        block, seg = f.stem.rsplit("_s", 1)
        if (block, seg) not in done:
            print(f"The previous run ({f.stem}) did not finish normally; recovering from its log.")
            rows = finish_segment(block, int(seg), int(f.read_text()), None)
            verify_segment(block, int(seg), rows)


def valid_slots(block: str) -> set[int]:
    j = [r for r in read_journal() if r["block"] == block]
    lost = {(r["seg"], r["ds_episode"]) for r in j if r["status"] == "lost"}
    return {int(r["slot"]) for r in j if r["status"] == "valid" and (r["seg"], r["ds_episode"]) not in lost}


def block_names() -> list[str]:
    return [f"b{i:02d}" for i in range(1, ROUNDS * len(REPOS) + 1)]


# ---------------------------------------------------------------- preflight
def read_pose() -> dict:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    arm = SO101Follower(SO101FollowerConfig(port="/dev/so101_follower", id="follower"))
    arm.bus.connect()
    try:
        return arm.bus.sync_read("Present_Position", num_retry=3)
    finally:
        arm.bus.disconnect(disable_torque=False)


def grab(tag: str) -> dict:
    import cv2

    (ROOT / "preflight").mkdir(exist_ok=True)
    out = {}
    for cam in ("top", "wrist"):
        c = cv2.VideoCapture(f"/dev/cam_{cam}", cv2.CAP_V4L2)
        frame = None
        for _ in range(15):
            ok, f = c.read()
            frame = f if ok else frame
        c.release()
        if frame is None:
            return {}
        cv2.imwrite(str(ROOT / "preflight" / f"{tag}_{cam}.jpg"), frame)
        out[cam] = round(float(frame.mean()), 1)
    return out


def preflight(tag: str, cameras: bool = True) -> str:
    note = []
    for dev in ("cam_top", "cam_wrist", "so101_follower"):
        if not Path("/dev", dev).exists():
            sys.exit(f"/dev/{dev} is missing. Check the cable and run again.")
    if cameras:
        b = grab(tag)
        if not b:
            sys.exit("Could not read a camera frame. Check the cables and run again.")
        note.append(f"brightness={b}")
    while True:
        try:
            p = read_pose()
        except Exception as e:
            print(f"Could not read the arm joints ({type(e).__name__}). Check the arm power and USB.")
            p = None
        bad = {k: round(p[k] - v, 1) for k, v in POSE.items() if abs(p[k] - v) > POSE_TOL} if p else {"read": "failed"}
        if not bad:
            break
        print(f"Start pose differs from the reference (difference): {bad}")
        if input("Adjust the arm, then Enter (continue as is: s): ").strip().lower() == "s" and p:
            note.append(f"pose_skipped={bad}")
            break
    return " ".join(note)


# ---------------------------------------------------------------- running
def say(text: str) -> None:
    try:
        subprocess.Popen(["spd-say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def mask(s: str) -> str:
    s = re.sub(r"act_tc\S*|act_so101\S*|\bACT\w*|/models/\S+|type=act\w*|\bm[0-9a-f]{6}\b", "***", s)
    return s


def banner(title: str, slot: int, count: str) -> None:
    print(f"\n{'=' * 46}\n  {title} · {count} · eraser: {pos(slot)}\n{'=' * 46}", flush=True)


def run_segment(block: str, seg: int, start_slot: int, n: int, policy: str, title: str) -> int:
    env = dict(os.environ, POLICY=policy, EVAL_NAME=f"rollout_abl_{block}_s{seg}",
               DATASET_ROOT=str(DATA / f"rollout_abl_{block}_s{seg}"),
               RESULTS_CSV=str(LOGS / f"{block}_s{seg}_unused.csv"), NUM_EPISODES=str(n),
               PYTHONUNBUFFERED="1", EPISODE_TIME_S="40", RESET_TIME_S="30", RESUME="false", DEVICE="cpu",
               HF_HUB_OFFLINE="1", N_ACTION_STEPS="", REVISION="")
    (LOGS / f"{block}_s{seg}.start").write_text(str(start_slot))
    t0 = time.time()
    tail: list[str] = []
    with log_name(block, seg).open("w") as log:
        def on_sigint(*_):
            log.write(f"{time.time():.2f} [wrapper] SIGINT\n")
            log.flush()

        old = signal.signal(signal.SIGINT, on_sigint)
        p = subprocess.Popen(["bash", str(REPO / "cmd_eval_rollout.sh")], cwd=REPO, env=env, text=True,
                             errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
        left, k = False, 0
        for line in p.stdout:
            line = line.rstrip("\n")
            log.write(f"{time.time():.2f} {line}\n")
            log.flush()
            tail = (tail + [line])[-12:]
            if m := re.search(r"Recording episode (\d+)", line):
                k, left = int(m[1]), False
                print(f"  ▶ Trial {start_slot + k + 1}/{TRIALS} running (eraser {pos(start_slot + k)})"
                      "   → end on success   ← misplaced (before the arm moves)   Esc stop", flush=True)
            elif "Left arrow key" in line:
                left = True
                print("  ← Discarding this trial", flush=True)
            elif "Escape key" in line:
                print("  Esc: stopping", flush=True)
            elif "Reset the environment" in line:
                nxt = start_slot + k + (0 if left else 1)
                print(f"\n  >>> Reset, 30 s. Next eraser position: {pos(nxt)}  (place it, withdraw your hand, then →)", flush=True)
                say(f"Next, P {nxt % 5 + 1}")
        code = p.wait()
        signal.signal(signal.SIGINT, old)
    usb = subprocess.run(["journalctl", "-k", "--since", f"@{int(t0)}", "--no-pager"], capture_output=True, text=True)
    hits = [x for x in usb.stdout.splitlines() if re.search(r"usb 3-(7|6)[ .:-].*(disconnect|error|not responding|disabled)", x)]
    if hits:
        print(f"!! {len(hits)} USB error lines. Check the cables. Example: {hits[0][-70:]}")
    if code != 0:
        print("\nThe run stopped. Last lines:")
        print("\n".join("  " + mask(x)[:150] for x in tail))
    return code


def verify_segment(block: str, seg: int, rows: list[dict]) -> None:
    """Mark trials whose recording cannot be read as lost (power loss or a killed process can leave the
    dataset unfinished). Every trial from the first unreadable one on is lost, so the block resumes
    from one position. Whether a trial is lost never depends on its outcome."""
    import numpy as np

    valid = sorted((r for r in rows if r["status"] == "valid"), key=lambda r: int(r["ds_episode"]))
    if not valid:
        return
    first_bad, why = None, ""
    try:
        from lerobot.datasets import LeRobotDataset

        d = LeRobotDataset("local/x", root=DATA / f"rollout_abl_{block}_s{seg}")
        ep = np.array(d.hf_dataset["episode_index"])
    except Exception as e:  # noqa: BLE001
        first_bad, why = 0, f"dataset: {type(e).__name__}: {str(e)[:80]}"
    if first_bad is None:
        for i, r in enumerate(valid):
            try:
                ix = np.where(ep == int(r["ds_episode"]))[0]
                if len(ix) < 30:
                    raise ValueError(f"{len(ix)} frames")
                for k in (ix[0], ix[-1]):
                    it = d[int(k)]
                    for cam in ("top", "wrist"):
                        if it[f"observation.images.{cam}"].shape[0] != 3:
                            raise ValueError(cam)
            except Exception as e:  # noqa: BLE001
                first_bad, why = i, f"episode {r['ds_episode']}: {type(e).__name__}: {str(e)[:80]}"
                break
    if first_bad is None:
        return
    lost = valid[first_bad:]
    append_journal([{**r, "time": datetime.now().isoformat(timespec="seconds"), "status": "lost", "reason": why}
                    for r in lost])
    print(f"!! {len(lost)} trials with unreadable recordings will be redone (from {lost[0]['position']}). Cause: {why}")


def cmd_next(args):
    key = load_key()
    recover()
    if plugin_sha() != key["plugin_sha256"] or sha(REPO / "cmd_eval_rollout.sh") != key["eval_script_sha256"]:
        sys.exit("The plugin or cmd_eval_rollout.sh changed after setup. Stopping.")
    todo = [b for b in block_names() if len(valid_slots(b)) < TRIALS]
    if not todo:
        sys.exit("All 30 blocks are done.")
    block = todo[0]
    idx = block_names().index(block)
    m = key["models"][key["order"][idx]]
    mdir = MODELS / m["dir"]
    if sha(mdir / "model.safetensors") != m["sha256"]:
        sys.exit("A model file changed after setup. Stopping.")
    execute(block, f"Round {idx // 3 + 1}/{ROUNDS} · block {idx + 1}/{len(block_names())}", str(mdir))


def execute(block: str, title: str, policy: str) -> None:
    start = len(valid_slots(block))
    seg = 1 + max((int(f.stem.rsplit("_s", 1)[1]) for f in LOGS.glob(f"{block}_s*.start")), default=0)
    n = TRIALS - start
    if start:
        print(f"Resuming an interrupted block. {n} trials left.")
    note = preflight(f"{block}_s{seg}")
    banner(title, start, f"from trial {start + 1}/{TRIALS}")
    input(f"Place the eraser at {pos(start)}, withdraw your hand, then Enter: ")
    append_journal([{"time": datetime.now().isoformat(timespec="seconds"), "block": block, "seg": seg, "slot": "",
                     "position": "", "ds_episode": "", "status": "segment_start", "reason": note, "seconds": ""}])
    code = run_segment(block, seg, start, n, policy, title)
    rows = finish_segment(block, seg, start, code)
    verify_segment(block, seg, rows)
    got = len(valid_slots(block))
    print("Check that every judgment of this block has been entered in the logging terminal.")
    print(f"\nBlock {'complete' if got >= TRIALS else 'incomplete'}: {got}/{TRIALS} trials. Next: python eval300/eval300_en.py "
          f"{'practice' if block == 'practice' else ''}")
    if block != "practice":
        print_status()


MANUAL = ROOT / "manual.csv"


def trial_states(path: Path) -> tuple[list[int], int | None]:
    """Finished and kept attempt indices k of one run's log, and the attempt now running."""
    done, cur, left = [], None, False
    for _t, line in read_log(path):
        if m := re.search(r"Recording episode (\d+)", line):
            cur, left = int(m[1]), False
        elif cur is None:
            continue
        elif "Left arrow key" in line:
            left = True
        elif "Re-record episode" in line:
            cur = None
        elif ("Reset the environment" in line or "control loop ended" in line) and not left and cur not in done:
            done.append(cur)
    running = cur if cur is not None and cur not in done else None
    return done, running


def cmd_log(_):
    """Second terminal: ask the operator's judgement after every trial. Never shows the model."""
    load_key()
    since = time.time()
    judged = set()
    if MANUAL.exists():
        with MANUAL.open() as f:
            judged = {(r["block"], r["seg"], r["ds_episode"]) for r in csv.DictReader(f)}
    print("Logging terminal. Asks after every trial in the evaluation terminal. Ctrl+C to quit.")
    print("Success and first grasp are asked separately for each trial.\n")
    shown = None
    while True:
        pending, now = [], None
        for st in sorted(LOGS.glob("*.start"), key=lambda f: f.stat().st_mtime):
            block, seg = st.stem.rsplit("_s", 1)
            if st.stat().st_mtime < since - 5 or not log_name(block, seg).exists():
                continue
            start = int(st.read_text())
            done, running = trial_states(log_name(block, seg))
            pending += [(block, seg, k, start + k) for k in done if (block, seg, str(k)) not in judged]
            if running is not None:
                now = start + running
        if not pending:
            msg = f"  … trial {now + 1}/{TRIALS} ({pos(now)}) running" if now is not None else "  … waiting for the next trial"
            if msg != shown:
                print(msg, flush=True)
                shown = msg
            time.sleep(0.5)
            continue
        block, seg, k, slot = pending[0]
        label = "Practice" if block == "practice" else f"Block {block_names().index(block) + 1}/{len(block_names())}"
        print(f"{label} · trial {slot + 1}/{TRIALS} ({pos(slot)}) finished")

        def ask(what: str) -> str:
            while True:
                x = input(f"  {what} (1 = yes, 0 = no, ? = unsure, Enter = skip): ").strip()
                if x in ("", "0", "1", "?"):
                    return x
                print("  Enter 0, 1 or ?.")

        succ = ask("Task success?")
        first = ask("First grasp succeeded?")
        new = not MANUAL.exists()
        with MANUAL.open("a", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(["time", "block", "seg", "slot", "position", "ds_episode", "success", "first_grasp"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), block, seg, slot, pos(slot), k, succ, first])
        judged.add((block, seg, str(k)))
        shown = None


def cmd_practice(_):
    key = load_key()
    recover()
    if len(valid_slots("practice")) >= TRIALS:
        sys.exit("The practice block is already done.")
    execute("practice", "Practice (A, not counted)", str(MODELS / key["models"]["A"]["dir"]))


def print_status() -> None:
    done = sum(len(valid_slots(b)) for b in block_names())
    full = sum(len(valid_slots(b)) >= TRIALS for b in block_names())
    j = [r for r in read_journal() if r["block"] != "practice"]
    print(f"Done {full}/{len(block_names())} blocks, {done}/300 trials · discarded {sum(r['status'] == 'discarded' for r in j)}, "
          f"interrupted {sum(r['status'] == 'interrupted' for r in j)}, lost recordings {sum(r['status'] == 'lost' for r in j)}")


def cmd_status(_):
    print_status()


# ---------------------------------------------------------------- blinded judging
def cmd_sheets(_):
    """One contact sheet per valid trial under a random id. Neither block nor model is shown."""
    import cv2
    import numpy as np
    from lerobot.datasets import LeRobotDataset

    sys.path.insert(0, str(Path.home() / "repo/dataset/wp12_probe"))
    from labels import blob

    if any(len(valid_slots(b)) < TRIALS for b in block_names()) and not os.environ.get("EVAL300_PARTIAL"):
        sys.exit("Judging starts after all 300 trials are done.")
    SHEETS.mkdir(exist_ok=True)
    mapf = KEY / "trial_ids.json"
    trials = [r for r in read_journal() if r["status"] == "valid" and r["block"] != "practice"]
    if mapf.exists():
        ids = json.loads(mapf.read_text())
        if len(ids) != len(trials):
            sys.exit("trial_ids.json does not match the current journal.")
    else:
        order = list(range(len(trials)))
        random.Random(secrets.randbits(64)).shuffle(order)
        ids = {f"T{i + 1:03d}": [trials[j][c] for c in ("block", "seg", "ds_episode", "position")] for i, j in enumerate(order)}
        mapf.write_text(json.dumps(ids))
    cache: dict = {}
    rows = []
    for tid, (block, seg, ep, position) in sorted(ids.items()):
        name = f"rollout_abl_{block}_s{seg}"
        if name not in cache:
            d = LeRobotDataset("local/x", root=DATA / name)
            cache[name] = (d, np.array(d.hf_dataset["episode_index"]))
        d, e = cache[name]
        ix = np.where(e == int(ep))[0]
        imgs = []
        for k in np.linspace(0, len(ix) - 1, 24).astype(int):
            it = d[int(ix[k])]
            pair = [cv2.resize(cv2.cvtColor((it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype("uint8"),
                                            cv2.COLOR_RGB2BGR), (200, 150)) for c in ("top", "wrist")]
            v = np.vstack(pair)
            cv2.putText(v, f"{tid} {k / 30:.0f}s", (3, 14), 0, 0.42, (0, 0, 255), 1)
            imgs.append(v)
        cv2.imwrite(str(SHEETS / f"{tid}.png"), np.vstack([np.hstack(imgs[i:i + 8]) for i in (0, 8, 16)]))
        bs = [b for b in (blob(d[int(ix[min(k, len(ix) - 1)])]["observation.images.top"]) for k in (0, 10, 20, 30)) if b]
        xy = np.median(np.array([b[:2] for b in bs]), 0) if bs else None
        near = min(POS_XY, key=lambda q: math.dist(POS_XY[q], xy)) if xy is not None else ""
        rows.append({"id": tid, "expected": position, "start_x": "" if xy is None else round(float(xy[0])),
                     "start_y": "" if xy is None else round(float(xy[1])), "nearest": near,
                     "seconds": round(len(ix) / 27.6, 1), "success": "", "first_grasp": "", "hand": "", "note": ""})
        print(tid, end=" ", flush=True)
    f = ROOT / "judge.csv"
    if f.exists():
        print("\njudge.csv already exists; not overwriting it.")
        return
    with f.open("w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"\nJudging file: {f}")


# ---------------------------------------------------------------- analysis
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return f"{k}/{n} ({100 * p:.0f}%, {100 * (c - h):.0f}-{100 * (c + h):.0f}%)"


def fisher(a, n, b, m):
    K, t = a + b, math.comb(n + m, a + b)
    lo = max(0, K - m)
    ps = [math.comb(n, i) * math.comb(m, K - i) / t for i in range(lo, min(n, K) + 1)]
    return sum(p for p in ps if p <= ps[a - lo] * (1 + 1e-9))


def round_permutation(data, x, y, col, iters=20000):
    """Two-sided test that shuffles the two models' block labels inside each round."""
    cells = {}
    for r in data:
        if r["model"] in (x, y):
            cells.setdefault(r["round"], {x: 0, y: 0})[r["model"]] += r[col]
    diffs = [c[x] - c[y] for c in cells.values()]
    obs, rng = abs(sum(diffs)), random.Random(0)
    hit = sum(abs(sum(d * rng.choice((-1, 1)) for d in diffs)) >= obs for _ in range(iters))
    return (hit + 1) / (iters + 1)


def cmd_analyze(_):
    with (ROOT / "judge.csv").open() as f:
        j = {r["id"]: r for r in csv.DictReader(f)}
    missing = [i for i, r in j.items() if r["success"] not in "01" or r["first_grasp"] not in "01" or r["success"] == "" or r["first_grasp"] == ""]
    if missing:
        sys.exit(f"Missing judgments: {len(missing)} trials (e.g. {missing[:5]})")
    key, ids = load_key(), json.loads((KEY / "trial_ids.json").read_text())
    data = []
    for tid, (block, _seg, _ep, position) in ids.items():
        i = block_names().index(block)
        data.append({"id": tid, "model": key["order"][i], "round": i // 3 + 1, "pos": position, "hand": j[tid]["hand"],
                     "success": int(j[tid]["success"]), "first_grasp": int(j[tid]["first_grasp"])})
    for name, sub in (("All trials", data), ("Excluding hand interventions", [r for r in data if r["hand"] in ("", "0")])):
        print(f"\n[{name}] {len(sub)} trials")
        for col in ("success", "first_grasp"):
            for m in "ARC":
                v = [r[col] for r in sub if r["model"] == m]
                per = " ".join(f"{q}:{sum(r[col] for r in sub if r['model'] == m and r['pos'] == q)}" for q in POS_XY)
                print(f"  {col:<12}{m} {wilson(sum(v), len(v))}  {per}")
            for x, y in (("C", "A"), ("R", "A"), ("C", "R")):
                a, b = ([r[col] for r in sub if r["model"] == m] for m in (x, y))
                print(f"    {x} vs {y} Fisher p={fisher(sum(a), len(a), sum(b), len(b)):.3f} "
                      f"round permutation p={round_permutation(sub, x, y, col):.3f}")
    print("\nfirst_grasp per round (A/R/C):", [[sum(r["first_grasp"] for r in data if r["round"] == n and r["model"] == m) for m in "ARC"] for n in range(1, ROUNDS + 1)])
    st = [r for r in read_journal() if r["block"] != "practice"]
    if MANUAL.exists():
        with MANUAL.open() as f:
            man = {(r["block"], r["seg"], r["ds_episode"]): r for r in csv.DictReader(f)}
        for col in ("success", "first_grasp"):
            pairs = [(tid, man[k][col], j[tid][col]) for tid, (b, sg, ep, _p) in ids.items()
                     if (k := (b, str(sg), str(ep))) in man and man[k][col] in ("0", "1")]
            diff = [t for t, a, b in pairs if a != b]
            print(f"Live vs video judgment, {col}: {len(pairs) - len(diff)}/{len(pairs)} agree, differing trials {sorted(diff)}")
    print("Discarded/interrupted:", [(r["block"], r["slot"], r["status"], r["reason"]) for r in st if r["status"] in ("discarded", "interrupted")])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", nargs="?", default="next", choices=["setup", "next", "practice", "log", "status", "sheets", "analyze"])
    a = p.parse_args()
    globals()[f"cmd_{a.command}"](a)


if __name__ == "__main__":
    main()
