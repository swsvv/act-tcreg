# ACT + Temporal Context Regularization on SO-101

[한국어](README.ko.md) | [Report](REPORT.md)

- Temporal Context Regularization (TCReg) is a self-supervised method that regularizes the latent space using temporal context from offline trajectories.
- It was proposed to build context-aware encoders for latent world models ([paper](https://dcollection.korea.ac.kr/srch/srchDetail/000000319647?localeParam=en), [code](https://github.com/swsvv/temporal-context-wm)).
- This project adds TCReg to the image encoder of Action Chunking with Transformers (ACT) ([Zhao et al., 2023](https://arxiv.org/pdf/2304.13705)), an imitation-learning policy, and evaluates it on a pick-and-place task with a real SO-101 arm.

## TL;DR

- **Better encoder representations raised ACT's pick-and-place success**
    - TCReg trains the encoder to build its latent space with temporal context from offline trajectories, and was applied to ACT on an SO-101 arm.
    - The policies were trained and evaluated on a pick-and-place task (pick up an eraser and place it in a basket).
- **Extending an encoder regularization method from earlier work to a real-robot policy**
    - TCReg, an encoder regularization method proposed in earlier work, was adapted to an imitation-learning policy (ACT) on a real robot.
    - Trained on real-robot demonstrations, it still improved performance with a model architecture and environment different from the original work.
- **Same training data**
    - All three models (ACT, ACT + VCReg, ACT + TCReg) used the same 50 teleoperated demonstrations, the same architecture and the same inference procedure.
    - TCReg only adds an auxiliary loss on the image encoder.
- **Blinded evaluation (300 trials) and statistical analysis**
    - Each model ran 100 trials, 300 in total, under a blinded protocol.
    - ACT + TCReg raised task success from 38% to 62% (+24 pp, p = 0.001).
- **Cost**
    - Training took about three times longer, because neighboring frames are encoded to learn the temporal context. Inference is unchanged.
    - Action-chunk inference on the CPU took about 290 ms (median) for all three models ([report, Section 2.5](REPORT.md#25-inference)).

## Experiment summary

- Method
    - TCReg was adapted to ACT.
    - A projector on the encoder output keeps the location of the small eraser, and the TC loss is applied on top of it.
- Code
    - Implemented as `act_tc`, a LeRobot policy plugin.
    - It needs no change to LeRobot, and the trained policy runs on the unchanged ACT inference path.
- Data
    - Two cameras (wrist and top) were set up on the SO-101, and 50 teleoperated demonstrations were recorded.
- Evaluation
    - A blinded evaluation protocol was designed and 300 trials were run.
    - The run order of the models was drawn at random, every trial was judged independently by two judges, and every run was logged ([report, Section 3](REPORT.md#3-evaluation-protocol)).
- Analysis
    - The model differences were tested for statistical significance, with confidence intervals and p-values.

## Temporal Context Regularization

<p align="center">
  <img src="figures/arch_tcreg.png" alt="Architecture of Temporal Context Regularization" width="760">
  <br>
  <b>Figure 1. Temporal Context Regularization (TCReg)</b>
</p>

- **Right**: the setting in which TCReg was proposed. An encoder maps each observation $`o_t`$ to a latent $`z_t`$, a predictor forecasts the next latent from $`z_t`$ and the action $`a_t`$ (L2 loss), and the VC and TC losses regularize $`z_t`$.
- **Left**: the TC loss. In each window of latents, the masked positions (grey) are predicted by the Context Encoder, a small Transformer, from the others (context loss), and the outputs $`c_t`$ and $`c_{t+1}`$ of two consecutive windows are kept close (temporal loss).
- **Changes**: in ACT + TCReg the predictor and the L2 loss are replaced by the ACT policy and its behavior-cloning loss, the window has $`k = 3`$ instead of the $`k = 2`$ drawn here, and the losses act on a spatial projector of the encoder output.

## How ACT + TCReg works

- The diagram below shows how TCReg is attached to ACT.

```text
┌──────────────┐   ┌────────────┐   ┌─────────────┐   ┌──────────┐   ┌──────────────────┐
│ camera frame │   │  ResNet18  │   │     ACT     │   │  action  │   │   L1 + KL loss   │
│ top + wrist  │──►│  encoder   │──►│ transformer │──►│  chunk   │──►│ behavior cloning │
└──────────────┘   └──────┬─────┘   └─────────────┘   └──────────┘   └──────────────────┘
                          │
                          │  same encoder, 8-frame clip around the sample
                          │
                ┌╌╌╌╌╌╌╌╌╌▼╌╌╌╌╌╌╌╌╌ TCReg: training only ╌╌┐
                ╎ ┌──────────────┐   ┌────────────────────┐ ╎
                ╎ │  projector   │   │ TC loss + VC loss  │ ╎
                ╎ │ keeps layout │──►│   (see Figure 1)   │ ╎
                ╎ └──────────────┘   └────────────────────┘ ╎
                └╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┘
```

- The top row is ACT, trained as usual with its behavior-cloning loss (**it is the only part that runs at inference**).
- During training, the same encoder also encodes the 8 frames around each sample.
- The projector maps these frames to latents, and the TC and VC losses on them flow back into the encoder (the losses in the TCReg box are shown in Figure 1).
- **The projector and the TCReg modules are dropped after training.**

## Experimental setup

| Item       | Details                                                                                                  |
| ---------- | -------------------------------------------------------------------------------------------------------- |
| Robot      | SO-101 arm, overhead (`top`) and `wrist` cameras, 640×480 at 30 fps                                      |
| Task       | Pick up an eraser from one of five start positions and place it in a fixed basket                        |
| Data       | 50 teleoperated demonstrations                                                                           |
| Evaluation | Run order randomized and fixed before the trials, model names hidden, every trial judged by the operator and by a second judge from video |

<p align="center">
  <img src="figures/act-tc-start-positions.png" alt="Top-camera view of the table with the eraser at the five start positions P1 to P5 and the basket" width="560">
  <br>
  <b>Figure 2. Start positions P1–P5 (composite of the trials' first frames)</b>
</p>

- The three models share the ACT architecture, the ImageNet-pretrained ResNet18 encoder and the inference path.

| Model       | What is added                                                                                                              |
| ----------- | -------------------------------------------------------------------------------------------------------------------------- |
| ACT         | Nothing (baseline)                                                                                                         |
| ACT + VCReg | Projector on the encoder, with VICReg variance and covariance terms ([Bardes et al., 2022](https://arxiv.org/abs/2105.04906)) |
| ACT + TCReg | ACT + VCReg, plus the TC loss on the same projector                                                                        |

## Results

### Measure

- Task success: at the end of the trial the eraser is inside the basket and the gripper has released it.
- For the definitions and the secondary measure, see [report, Section 3.3](REPORT.md#33-outcome-measures).

<p align="center">
  <img src="figures/act-tc-task-success.png" alt="Task success rates of the three models" width="360">
  <br>
  <b>Figure 3. Task success rates of the three models</b>
</p>

- Each bar is 100 real-robot trials, and the error bars are Wilson 95% confidence intervals.
- ACT + TCReg has the highest rate.

| Model           | Task success (95% CI) |
| --------------- | --------------------- |
| ACT             | 38% (29.1–47.8%)      |
| ACT + VCReg     | 45% (35.6–54.8%)      |
| **ACT + TCReg** | **62%** (52.2–70.9%)  |

### Differences between the models

| Comparison | Difference | p-value | 95% CI |
| --- | ---: | ---: | --- |
| ACT + TCReg vs ACT | **+24 pp** | **0.001** | +10.2 to +36.6 pp |
| ACT + VCReg vs ACT | +7 pp | 0.389 | −6.6 to +20.2 pp |
| ACT + TCReg vs ACT + VCReg | +17 pp | 0.023 | +3.2 to +29.9 pp |

- Differences are in percentage points, with Newcombe 95% confidence intervals and two-sided Fisher exact tests over all 300 trials.
- A difference is significant when p < 0.05 and its confidence interval does not include zero.
- Further analyses of the same comparisons are in the [report, Section 5](REPORT.md#5-robustness).

## Demonstration video

https://github.com/user-attachments/assets/80fb278a-785e-4ea6-b406-453f5d73f962

<p align="center">
  <b>Video 1. A successful trial of ACT + TCReg (start position P1)</b>
</p>

- Top and wrist cameras (real time)
- Results by start position, with example trials from all three models and a failure of ACT + TCReg, are in the [report, Section 4.3](REPORT.md#43-results-by-start-position).

## Models

- The three evaluated checkpoints are on the Hugging Face Hub.
- ACT + VCReg and ACT + TCReg need the `act_tc` plugin (`pip install ./lerobot_policy_act_tc`) to load.

| Model | Checkpoint |
| --- | --- |
| ACT | [swsvv/act_so101_eraser_basket_3090](https://huggingface.co/swsvv/act_so101_eraser_basket_3090/tree/8a62595c323fae1657ae1d4d5f05b75d35c37a30) |
| ACT + VCReg | [swsvv/act_tc_so101_eraser_basket_R](https://huggingface.co/swsvv/act_tc_so101_eraser_basket_R/tree/713fee5f0e4f5dd0f6b02f812adf642ccfad3aac) |
| ACT + TCReg | [swsvv/act_tc_so101_eraser_basket_C](https://huggingface.co/swsvv/act_tc_so101_eraser_basket_C/tree/6c6d90585d8ebc7cb598a180889b2ac784ecd74d) |


## Commands

### Training

- All three models are trained with `lerobot-train` from LeRobot `afbf3f14` (v0.6.2) on one RTX 3090.
- ACT + VCReg and ACT + TCReg use the `act_tc` plugin in `lerobot_policy_act_tc/`.
- LeRobot registers it automatically once it is installed.
- Dataset (50 demonstrations): [swsvv/so101_eraser_basket](https://huggingface.co/datasets/swsvv/so101_eraser_basket)
- The seed is LeRobot's default (1000), and all other settings are the plugin defaults.

```bash
pip install "lerobot[training] @ git+https://github.com/huggingface/lerobot.git@afbf3f14"
pip install ./lerobot_policy_act_tc
DATASET=swsvv/so101_eraser_basket

# ACT
lerobot-train --dataset.repo_id=$DATASET --policy.type=act \
  --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --steps=50000 --output_dir=outputs/train/act

# ACT + VCReg (TC loss off)
lerobot-train --dataset.repo_id=$DATASET --policy.type=act_tc --policy.lambda_tc=0 \
  --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --steps=50000 --output_dir=outputs/train/act_vcreg

# ACT + TCReg
lerobot-train --dataset.repo_id=$DATASET --policy.type=act_tc --policy.lambda_tc=0.1 \
  --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --steps=50000 --output_dir=outputs/train/act_tcreg
```

### Real-robot evaluation

- `eval300/eval300_en.py` runs the whole 300-trial evaluation step by step (`eval300.py` is the same script with Korean messages).
- For each block, `cmd_eval_rollout.sh` runs the policy 10 times with `lerobot-rollout` and records the cameras.
- Trials last at most 40 s, with a 30 s reset, and inference runs on the CPU.

```bash
python eval300/eval300_en.py setup     # download the three models; draw and fix the random block order
python eval300/eval300_en.py next      # run the next block (10 trials); repeat until all 30 blocks are done
python eval300/eval300_en.py log       # (second terminal) the operator enters whether each trial succeeded
python eval300/eval300_en.py status    # show progress
python eval300/eval300_en.py sheets    # make judging images for the second judge (random IDs, no model shown)
python eval300/eval300_en.py analyze   # after all judgments, reveal the models and compute the results
```

- Keys during a trial:

| Key | Action |
| --- | --- |
| → | End the trial early after success |
| ← | Discard a trial whose eraser was misplaced before the arm moved |
| Esc | Stop the block |

### Analysis

- The results figure and the further analyses can be rebuilt from `eval300/results/results_unblinded.csv` alone.

```bash
# Success-rate figure (Figure 3)
uv run --no-project --with matplotlib python eval300/plot_results.py

# Further analyses in the report, Section 5 (output matches extra_stats_output.txt)
uv run --no-project --with scipy --with statsmodels --with pandas python eval300/extra_stats.py

# CPU loop timing per model in the report, Section 2.5 (output matches timing_output.txt)
python eval300/timing_stats.py
```

## Data files

- The model weights are on the Hugging Face Hub (see [Models](#models)).
- Paths are relative to this document. The raw files and scripts use single-letter model labels, fixed when the run order was committed: A = ACT, R = ACT + VCReg, C = ACT + TCReg.

| File | Contents |
| --- | --- |
| `eval300/results/COMMITMENT.txt` | SHA-256 of the run order and its creation time, recorded before the evaluation |
| `eval300/results/key/schedule.json` | Model order for the 30 blocks and model checkpoints; matches the committed hash |
| `eval300/results/key/trial_ids.json` | Random judging IDs mapped to block, slot and start position |
| `eval300/results/journal.csv` | Execution log: valid and discarded trials, block start and end |
| `eval300/results/manual.csv` | Live judgments by the operator |
| `eval300/results/second_judge.csv` | Blind judgments by the second judge from contact sheets |
| `eval300/results/judge.csv` | Final judgments after disagreements were resolved from video |
| `eval300/results/results_unblinded.csv` | One row per trial: model, round, block, slot, position, outcomes |
| `eval300/results/analyze_output.txt` | Output of the trial-level analysis (`eval300.py analyze`, Korean messages) |
| `eval300/results/analyze_output_en.txt` | The same output from `eval300_en.py analyze` |
| `eval300/results/extra_stats_output.txt` | Output of the further analyses (report, Section 5) |
| `eval300/results/timing_output.txt` | Output of the CPU loop timing per model (report, Section 2.5) |
| `eval300/results/logs/` | LeRobot rollout log of each block, read by `timing_stats.py` (home directory paths replaced by `~`) |

## License

- [Apache License 2.0](LICENSE)
- The `act_tc` plugin builds on [LeRobot](https://github.com/huggingface/lerobot), which is also licensed under Apache 2.0.
