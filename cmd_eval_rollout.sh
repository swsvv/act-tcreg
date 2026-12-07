#!/usr/bin/env bash
# WP-02 real-robot evaluation: run the trained ACT policy on the SO-101 follower for N episodes
# and record them (videos + state/action) to a local dataset. No HF upload, no leader arm.
# Ports, camera names and max_relative_target match cmd_teleop_record.sh (cameras must be top/wrist).
#
# Eraser start position per episode cycles P1 -> P5 (episode i -> P((i % 5) + 1)), 4 times each.
# Results are typed by hand into the CSV printed at startup (one row per episode).
#
# Usage: bash cmd_eval_rollout.sh                                   -> 20 episodes, final model
#        REVISION=020000 bash cmd_eval_rollout.sh                    -> a mid-training checkpoint
#        NUM_EPISODES=1 EVAL_NAME=rollout_try bash cmd_eval_rollout.sh  -> quick trial (keep out of the 20)
#        RESUME=true bash cmd_eval_rollout.sh                        -> add episodes to an existing eval set
#        N_ACTION_STEPS=30 bash cmd_eval_rollout.sh                  -> re-plan every 30 steps (1 s) instead of 100
# Keys during rollout: Right arrow = end episode/reset early, Left arrow = discard and redo, Esc = stop.
set -euo pipefail

HF_USER="${HF_USER:-swsvv}"
POLICY="${POLICY:-${HF_USER}/act_so101_eraser_basket}"
REVISION="${REVISION:-}"
EVAL_NAME="${EVAL_NAME:-rollout_so101_eraser_basket}"
# lerobot-rollout requires new dataset names to start with "rollout_" (rollout/context.py).
case "${EVAL_NAME}" in rollout_*) ;; *) EVAL_NAME="rollout_${EVAL_NAME}" ;; esac
TASK="${TASK:-Pick up the eraser and place it in the basket}"
NUM_EPISODES="${NUM_EPISODES:-20}"
EPISODE_TIME_S="${EPISODE_TIME_S:-40}"
RESET_TIME_S="${RESET_TIME_S:-30}"
RESUME="${RESUME:-false}"
DATASET_ROOT="${DATASET_ROOT:-$HOME/repo/dataset/${EVAL_NAME}}"
DEVICE="${DEVICE:-cpu}"
FOLLOWER_PORT="${FOLLOWER_PORT:-/dev/so101_follower}"
LIFT_LIMIT="${LIFT_LIMIT:-10}"
OTHER_LIMIT="${OTHER_LIMIT:-10}"
SHOW_RERUN="${SHOW_RERUN:-false}"
# Actions executed per inference (ACT default 100 = 3.3 s open loop). Lower = more re-planning, more pauses.
N_ACTION_STEPS="${N_ACTION_STEPS:-}"

RESULTS_CSV="${RESULTS_CSV:-$HOME/repo/dataset/${EVAL_NAME}_results.csv}"
if [ ! -f "${RESULTS_CSV}" ]; then
    {
        echo "episode,position,success,failure_type,notes"
        for i in $(seq 0 $((NUM_EPISODES - 1))); do echo "${i},P$((i % 5 + 1)),,,"; done
    } > "${RESULTS_CSV}"
fi
echo "Policy: ${POLICY}${REVISION:+ @ ${REVISION}}  device=${DEVICE}"
echo "Recording to: ${DATASET_ROOT}"
echo "Fill results in: ${RESULTS_CSV}"
echo "Position order: episode 0=P1, 1=P2, 2=P3, 3=P4, 4=P5, 5=P1, ..."

# Mid-training checkpoints exist only under checkpoints/<step>/pretrained_model/ on the Hub
# (the repo root gets the final model at the end), so download that subfolder and use it locally.
if [ -n "${REVISION}" ] && [ ! -e "${POLICY}" ]; then
    CKPT_DIR="$HOME/repo/dataset/policies/$(basename "${POLICY}")"
    hf download "${POLICY}" --include "checkpoints/${REVISION}/pretrained_model/*" --local-dir "${CKPT_DIR}" >/dev/null
    POLICY="${CKPT_DIR}/checkpoints/${REVISION}/pretrained_model"
    echo "Using local checkpoint: ${POLICY}"
fi

POLICY_ARGS=()
if [ -n "${N_ACTION_STEPS}" ]; then
    POLICY_ARGS=(--policy.n_action_steps="${N_ACTION_STEPS}")
    echo "n_action_steps override: ${N_ACTION_STEPS}"
fi

lerobot-rollout \
    --strategy.type=episodic \
    --policy.path="${POLICY}" \
    "${POLICY_ARGS[@]}" \
    --device="${DEVICE}" \
    --robot.type=so101_follower \
    --robot.port="${FOLLOWER_PORT}" \
    --robot.id=follower \
    --robot.max_relative_target="{shoulder_pan: ${OTHER_LIMIT}, shoulder_lift: ${LIFT_LIMIT}, elbow_flex: ${LIFT_LIMIT}, wrist_flex: ${OTHER_LIMIT}, wrist_roll: ${OTHER_LIMIT}, gripper: ${OTHER_LIMIT}}" \
    --robot.cameras='{
        top: {type: opencv, index_or_path: /dev/cam_top, width: 640, height: 480, fps: 30},
        wrist: {type: opencv, index_or_path: /dev/cam_wrist, width: 640, height: 480, fps: 30},
    }' \
    --dataset.single_task="${TASK}" \
    --dataset.repo_id="${HF_USER}/${EVAL_NAME}" \
    --dataset.root="${DATASET_ROOT}" \
    --dataset.no_stamp=true \
    --dataset.num_episodes="${NUM_EPISODES}" \
    --dataset.episode_time_s="${EPISODE_TIME_S}" \
    --dataset.reset_time_s="${RESET_TIME_S}" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
    --dataset.push_to_hub=false \
    --resume="${RESUME}" \
    --display_data="${SHOW_RERUN}"
