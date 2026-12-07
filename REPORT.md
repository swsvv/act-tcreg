# ACT + Temporal Context Regularization on SO-101: Full Report

English | [한국어](REPORT.ko.md) | [README](README.md)

Temporal Context Regularization (TC) is a self-supervised objective that regularizes an encoder's latent space with temporal context from offline trajectories ([paper](https://dcollection.korea.ac.kr/srch/srchDetail/000000319647?localeParam=en), [code](https://github.com/swsvv/temporal-context-wm)). It was proposed for the encoder of JEPA-based latent world models.

This report uses TC as a representation-learning objective for the encoder of an imitation-learning policy (ACT). The aim is to improve the ACT baseline using only the same data. Three policies were trained on the same 50 teleoperated demonstrations and evaluated on a real SO-101 arm, 100 blinded and interleaved trials each.

## 1. Overview

### Motivation

In the offline setting, encoders are often trained on trajectories with a per-time-step objective, such as predicting an action or the next latent state from the current observation. The frames around each time step, which describe how the scene is changing, are available in the offline data but unused.

### Temporal Context Regularization

TC uses this temporal context. Within a window of latent states $`[z_{t-k}, \ldots, z_{t+k}]`$, the center state is masked and a Transformer predicts it from its neighbors. A hinge loss keeps consecutive predictions close. The loss flows back into the encoder, so each latent must be predictable from its past and future. The Transformer is discarded after training, so inference cost is unchanged.

<p align="center">
  <img src="figures/arch_tcreg.png" alt="Architecture of Temporal Context Regularization" width="760">
  <br>
  <b>Figure 1. Temporal Context Regularization (TCReg)</b>
</p>

- **Right**: the setting in which TC was proposed. An encoder maps each observation $`o_t`$ to a latent $`z_t`$, a predictor forecasts the next latent from $`z_t`$ and the action $`a_t`$ (L2 loss), and the VC and TC losses regularize $`z_t`$.
- **Left**: the TC loss. In each window of latents, the masked positions (grey) are predicted by the Context Encoder (the Context Transformer of Section 2.3) from the others (context loss, $`\mathcal{L}_{\text{TC}}`$ in Section 2.3), and the outputs $`c_t`$ and $`c_{t+1}`$ of two consecutive windows are kept close (temporal loss, $`\mathcal{L}_{\text{hinge}}`$).

- In ACT + TCReg the predictor and the L2 loss are replaced by the ACT policy and its behavior-cloning loss, the window has $`k = 3`$ instead of the $`k = 2`$ drawn here, and the losses act on a spatial projector of the encoder output (Section 2.3).
- In a latent world model, planning searches over actions inside the encoder's latent space, so plan quality depends directly on that space. In the original world-model study, adding TC improved planning performance without changing the predictor or the planner: the gain came from the encoder alone.
- Imitation-learning policies also learn an encoder from offline trajectories. ACT trains its image encoder only through a behavior-cloning loss on single-time-step observations, a weak signal with 50 demonstrations.
- Because TC is a regularizer on the encoder that builds temporal context into the latent space, it is not tied to a particular model: it can be added to ACT without changing the policy or its inference path, with no extra labels or demonstrations, and can be applied in the same way to other methods that learn an encoder from offline data.

### Goal

This report addresses two questions:
1. **Can TC be applied in a real robot setting?**
2. **Can TC improve the ACT baseline without additional demonstrations?**

### Experiment

- Add TC as an auxiliary encoder loss to ACT on a real SO-101 pick-and-place task (an eraser into a basket).
- Train on **the same 50 demonstrations** and the same ResNet18 encoder as plain ACT.
- Measure real-robot performance and **compare it statistically** with the ACT baseline, and with a control that separates the effect of the TC loss.

### Evaluation

In ACT, TC is applied to the output of a projector on the encoder. To prevent this projected latent from collapsing, two regularization terms from VICReg ([Bardes et al., 2022](https://arxiv.org/abs/2105.04906)), variance and covariance regularization, are added on the projected latents in each batch. The variance term keeps the standard deviation of every dimension above a threshold. The covariance term decorrelates the dimensions. These two terms are referred to as VCReg.

Three models are compared:

| Model | Description |
| --- | --- |
| ACT | Plain ACT |
| ACT + VCReg | Plain ACT with the projector and VCReg added |
| ACT + TCReg | Plain ACT with the projector, VCReg and the TC loss added |

The comparisons:

| Comparison | What it measures |
| --- | --- |
| ACT + TCReg vs ACT | Improvement over the baseline |
| ACT + VCReg vs ACT | Effect of the projector and the VCReg terms alone |
| ACT + TCReg vs ACT + VCReg | Effect of the TC loss |

The evaluation was set up as follows:

- **Interleaving**
    - The three models ran in random order within each round.
- **Blinding**
    - Model names were hidden.
    - Each trial was judged independently by the operator (live) and by a second judge from video, without knowledge of the model.
- **Fixed in advance**
    - The outcome measures (task success and first-grasp success), the comparisons between models and the run order were fixed before the first trial.
- **Sample size**
    - 100 trials per model, about ±10 percentage points per rate.

## 2. Models

### 2.1 Task and data

- **Robot**
    - SO-101 follower arm.
    - Two cameras, `top` (overhead) and `wrist` (640×480, 30 fps).
- **Task**
    - Pick up an eraser and place it in a fixed basket.
    - The eraser starts at one of five fixed positions (P1–P5).
- **Data**
    - 50 teleoperated demonstrations (10 per position).
    - All three models use this same dataset.

<p align="center">
  <img src="figures/act-tc-start-positions.png" alt="Top-camera view of the table with the eraser at the five start positions P1 to P5 and the basket" width="560">
  <br>
  <b>Figure 2. Start positions P1–P5</b>
</p>

Top camera. Composite of the first frames of five evaluation trials, one per position.

### 2.2 Compared models

| Model | Encoder training signal |
| --- | --- |
| ACT | Behavior-cloning loss only |
| ACT + VCReg | Behavior-cloning loss + VCReg terms on a projector |
| ACT + TCReg | Behavior-cloning loss + VCReg terms + TC loss on the same projector |

The three models share the ACT architecture, the ImageNet-pretrained ResNet18 encoder, the action head and the inference path. The projector and the Context Transformer are used only during training.

### 2.3 Applying TC to ACT

The auxiliary losses act on the output feature maps of the ResNet18 encoder, which are also the input of the ACT transformer.

- **Projector**
    - For each frame, the feature maps of both cameras pass through a small convolutional projector (1×1 conv, 3×3 stride-2 conv, linear) into a single 256-dimensional latent.
    - The eraser is small: it occupies about one of the 20 × 15 = 300 cells of each camera's feature map, so averaging over the whole map (global pooling) would wash it out.
    - The projector therefore keeps the spatial layout.
- **Temporal window**
    - Each window holds 7 latents (k = 3) spaced 10 frames (0.33 s) apart, covering ±1 s.
    - With a stride of one frame at 30 fps, adjacent frames would be nearly identical and the center could be reconstructed by copying a neighbor.
- **Clips**
    - During training, a clip of 8 frames, spaced 10 frames apart, is loaded around each sample (7 frames for the first window with $`k = 3`$, plus 1 frame for the shifted window), giving two consecutive window centers for the hinge loss.
    - Four clips per batch enter the auxiliary loss.
    - The behavior-cloning loss still sees only the current frame.
- **TC loss**
    - The TC loss measures how well the masked center frame is predicted from the surrounding frames. It is computed in five steps.
    - **Step 1. Predict the masked center frame**
        - The center of the 7-frame window (±1 s) is masked, and 20% of the other positions are also masked at random.
        - The Context Transformer (a 2-layer Transformer) predicts the center frame's latent from the visible frames.
    - **Step 2. Set the target**
        - The target is the actual latent of the center frame (after the batch-mean subtraction below).
    - **Step 3. Hold the target fixed to prevent collapse**
        - No gradient flows into the target (stop-gradient).
        - If the target were trained as well, the encoder could make every frame the same and turn the task trivial (collapse), so the target is held fixed and only the prediction moves toward it.
    - **Step 4. Compare direction, not size**
        - The prediction and the target are each scaled to length 1 (L2 normalization).
        - If size were compared too, the encoder could lower the loss just by making all latents smaller, without predicting the state. With length 1, only the direction, that is, which state the vector points to, remains, so the loss goes down only when the state is predicted correctly.
    - **Step 5. Turn the difference into one number**
        - 2 − 2 × cosine similarity is computed between the normalized prediction and target. This is the TC loss.
        - It equals the squared distance between the two unit vectors, so it ranges from 0 (same direction) through 2 (orthogonal) to 4 (opposite). It is averaged over the windows.
- **Subtracting the batch mean**
    - The frames in a batch mostly show the same scene. The table, basket, background and lighting stay the same; what changes is mainly the arm pose and the eraser position.
    - Without subtracting the mean, every latent carries a large shared scene component, so any two frames point in almost the same direction (cosine ≈ 1). Any frame offered as a prediction then gives a loss near zero, and the loss teaches nothing.
    - The batch mean (over all real frames of the 4 clips in the batch) is therefore subtracted from the target before normalization. The shared component disappears and only how this frame differs from the average remains, that is, the state of the arm and the eraser. To be right, the prediction must now capture the arm and object state at that moment.
- **Neighbor-copy baseline**
    - Copying a neighbor means taking the adjacent frame as the answer, without the Transformer. It is the easiest shortcut, and TC is useful only if the prediction does better.
    - With a stride of one frame (30 fps), neighbors are 1/30 s apart and nearly identical, so copying is almost correct and nothing is learned. With a stride of 10 frames (0.33 s), the arm moves visibly between neighbors and copying no longer works; subtracting the mean removes the shared background that makes copying look easy.
    - During training, the loss of a copy prediction (the mean of the two neighbors) was also logged. In ACT + TCReg training, copying was better at first, but from 6.4k steps the Context Transformer's prediction was better, and the gap widened by the end (measured on the training data).

    | Training step | TC loss | Neighbor-copy baseline |
    | --- | ---: | ---: |
    | 200 | 0.781 | 0.137 |
    | 6.4k | 0.598 | 0.870 |
    | 50k | 0.465 | 1.523 |

    - The model therefore does not copy the adjacent frame; it predicts the center moment from its context.
- **Hinge loss**
    - A hinge loss (coefficient 0.1, margin 0.1) keeps the predictions of the two consecutive centers close.
- **VCReg terms**
    - Computed over all valid frames of the selected clips (variance weight 0.1, covariance weight 0.004).
- **Optimization**
    - The projector and the Context Transformer start from scratch with learning rate 1e-4.
    - The rest of ACT keeps its default learning rate of 1e-5.

The total loss is

$$
\mathcal{L} = \mathcal{L}_{\text{ACT}} + 0.1\,\mathcal{L}_{\text{var}} + 0.004\,\mathcal{L}_{\text{cov}} + \lambda_{\text{TC}}\left(\mathcal{L}_{\text{TC}} + 0.1\,\mathcal{L}_{\text{hinge}}\right)
$$

with $`\lambda_{\text{TC}} = 0.1`$ for ACT + TCReg and $`\lambda_{\text{TC}} = 0`$ for ACT + VCReg. All coefficients were set once before training and were not tuned.

Differences from the original TC implementation:

| | Original TC | ACT version |
| --- | --- | --- |
| Frames in a window | Consecutive | 10 frames apart |
| Where the losses act | Encoder output | Spatial projector on the encoder, with VCReg terms |
| Target | As is | Batch mean subtracted |
| Window conditioning | Start and goal states | None |

### 2.4 Training

| | ACT | ACT + VCReg | ACT + TCReg |
| --- | --- | --- | --- |
| Steps | 50k | 50k | 50k |
| Batch size | 8 | 8 | 8 |
| Seed | 1000 | 1000 | 1000 |
| Hardware | RTX 3090 | RTX 3090 | RTX 3090 |
| Time per step | ~0.12 s | 0.363 s | 0.392 s |
| Total training time | ~1.7 h | ~5.2 h | ~5.5 h |

- **Shared settings**
    - ACT defaults otherwise (`chunk_size=100`, `n_action_steps=100`, no temporal ensembling), LeRobot pinned at `afbf3f14` (v0.6.2), no data augmentation.
- **Same baseline**
    - All three models were trained with the same dataset, training command and settings.
    - ACT + VCReg and ACT + TCReg add only the auxiliary modules to ACT and differ from each other only in the TC weight $`\lambda_{\text{TC}}`$.

### 2.5 Inference

All three models run the unchanged ACT inference path synchronously on a laptop CPU (11th Gen Intel Core i7-1165G7, 16 GB RAM). The auxiliary modules are not used at inference.

The control-loop timing per model was collected from the run logs of the 300-trial evaluation (100 episodes per model, `eval300/timing_stats.py`).

| Model       | Loop rate (median) | Mean work per tick | Slowest tick per episode: median | p95      | Max      | Ticks over 33.3 ms |
| ----------- | -----------------: | -----------------: | -------------------------------: | -------: | -------: | -----------------: |
| ACT         |           27.65 Hz |            10.1 ms |                         291.1 ms | 335.4 ms | 426.9 ms |              1.01% |
| ACT + VCReg |           27.65 Hz |            10.2 ms |                         291.5 ms | 389.4 ms | 427.1 ms |              1.02% |
| ACT + TCReg |           27.65 Hz |            10.1 ms |                         289.6 ms | 336.6 ms | 437.9 ms |              0.99% |

- With `n_action_steps=100`, the policy computes a new action chunk every 100 ticks, and that tick is the slowest one. The slowest tick per episode is therefore the chunk inference time measured on the robot (plus one loop step).
- The three models have the same inference time and loop rate. TCReg does not add inference cost.
- While a chunk is computed (about 0.3 s), the arm pauses roughly once every 3.6 s. This is the main reason the loop rate is below the 30 Hz target.

## 3. Evaluation protocol

### 3.1 Structure

- **Blocks**
    - A block is one model visiting the start positions in the order P1 → P5 twice (10 trials).
    - The evaluation consisted of 30 blocks.
    - Each model therefore ran 20 trials at every position.
- **Rounds**
    - Three consecutive blocks formed a round, with the three models once each in a random order.
    - Ten rounds gave 100 trials per model, 300 in total.
- **Commitment**
    - The run order was drawn and stored before the first trial, and was not opened until judging was complete.

### 3.2 Trial procedure

- **Start**
    - Each trial started from a fixed arm pose with the eraser placed at the scheduled position.
    - The basket stayed fixed throughout.
- **Duration**
    - A trial lasted at most 40 s, followed by a 30 s reset.
    - The operator ended a trial early only on success.
- **Execution**
    - Each block ran in one LeRobot process with synchronous CPU inference and `n_action_steps=100`.
- **No interference**
    - The operator did not touch the arm or the eraser during a trial.
- **Redos**
    - A trial could be redone only for an equipment failure or an operator placement error made before the arm moved.
    - A redo used the same model and position, regardless of the outcome, and every attempt was logged.
- **Position check**
    - The start position of every trial was later checked against the schedule by detecting the eraser in the first frames of the top camera.

### 3.3 Outcome measures

Both measures were defined before the evaluation:
- **Task success**
    - At the end of the trial, the eraser is inside the basket and the gripper has released it.
    - An eraser resting on the rim counts as failure.
- **First-grasp success**
    - When the gripper first closes, it lifts the eraser.
    - Pushing or slipping counts as failure.

Task success measures the outcome. First-grasp success isolates the precision of the initial approach. The two are closely linked: 123 of the 125 trials with a successful first grasp ended in success, while trials that missed the first grasp were rarely recovered (22 of 175), as the demonstrations contain no regrasping.

### 3.4 Blinding and judging

The evaluation was designed so that neither the run order nor the judgments could be adjusted after outcomes were seen.

**Allocation and commitment**
- **Run order**
    - After both new models had finished training, the `setup` command downloaded the three checkpoints and drew the run order with a random generator seeded from the operating system's cryptographic source: in each of the 10 rounds, the three models in a random order.
- **What was fixed**
    - The order was stored in `key/schedule.json` together with the Hub revision and SHA-256 of each model's weights, the hash of the plugin code and the hash of the rollout script.
    - `setup` also checked that ACT + VCReg and ACT + TCReg differed only in $`\lambda_{\text{TC}}`$.
- **Commitment**
    - The hash of the order file was recorded in `COMMITMENT.txt` before the evaluation, and the published `schedule.json` matches it.

**During the runs**
- **Hidden model identity**
    - Each model was stored in a directory with a random name (for example `m2c17f1`).
    - The console showed only the round, block, trial number and the next eraser position.
    - Error messages were filtered so that model names and paths did not appear.
- **Integrity checks**
    - Before each block, the script compared the hashes of the model weights, the plugin and the rollout script with the committed values and stopped if anything had changed.
- **Pre-block checks**
    - Before each block, the script checked that both cameras and the arm responded and that the arm was in the reference start pose (within 6° per joint).
    - The result, and any deviation the operator chose to accept, was written to the execution log.
- **Logging**
    - Every attempt, including discarded ones, was written to `journal.csv` with its block, slot, position and duration.

**Judgment 1: operator, live**

A second terminal (`log`) asked the operator, after every trial, whether the task and the first grasp had succeeded (1, 0 or unsure). It never showed the model. The answers are in `manual.csv`.

**Judgment 2: second judge, video**

After all 300 trials, the `sheets` command assigned every trial a random ID (T001–T300) in shuffled order and rendered a contact sheet of 24 evenly spaced frames from both cameras. Block, round, model and position were not shown. A second judge scored all 300 sheets without the model labels and without reading the operator's judgments until finished. The answers are in `second_judge.csv`.

**Agreement and resolution**

| Measure | Operator and second judge agree | Trials resolved from video |
| --- | --- | --- |
| Task success | 299 / 300 | 1 |
| First-grasp success | 296 / 300 | 4 |

The five disputed trials were decided by reviewing the full video. The final decision matched the operator in four of them and the second judge in one. The final judgments are in `judge.csv`.

**Unblinding**

The `analyze` command joins the random IDs to the run order only after every trial has a final judgment, and refuses to run otherwise.

**Further checks**
- **Start position**
    - The eraser was detected automatically in the first frames of every trial; all 300 start positions matched the schedule.
- **No hand contact**
    - No trial was flagged for a person touching the arm or the eraser.

### 3.5 Evaluation code

All evaluation steps are scripted:

| Script | What it does |
| --- | --- |
| `eval300/eval300.py` | Runs the whole evaluation step by step: `setup` (download the models; draw and fix the random run order), `next` (run the next block after the checks above), `log` (operator enters judgments), `status` (progress), `sheets` (judging images for the second judge), `analyze` (reveal the models and compute the results). `eval300_en.py` is the same script with English messages |
| `cmd_eval_rollout.sh` | Runs the policy 10 times with `lerobot-rollout` and records both cameras, joint states and actions |
| `eval300/timing_stats.py` | CPU loop timing per model in Section 2.5 (output: `eval300/results/timing_output.txt`) |
| `eval300/extra_stats.py` | Further analyses in Section 5 |
| `eval300/plot_results.py` | Success-rate figure (Figure 3) |
| `eval300/make_positions_figure.py` | Start-position figure (Figure 2) |
| `eval300/make_clips.py` | Video clips and GIFs in Section 4.3 |

## 4. Results

### 4.1 Success rates

<p align="center">
  <img src="figures/act-tc-overall.png" alt="Task and first-grasp success rates of the three models" width="560">
  <br>
  <b>Figure 3. Success rates of the three models</b>
</p>

Each bar is 100 trials. Error bars are Wilson 95% confidence intervals.

| Model | Task success (95% CI) | First-grasp success (95% CI) |
| --- | --- | --- |
| ACT | 38% (29.1–47.8%) | 28% (20.1–37.5%) |
| ACT + VCReg | 45% (35.6–54.8%) | 39% (30.0–48.8%) |
| **ACT + TCReg** | **62%** (52.2–70.9%) | **58%** (48.2–67.2%) |

ACT + TCReg achieved the highest rate on both measures.

### 4.2 Comparisons between models

Differences are in percentage points (pp), with Newcombe 95% confidence intervals (which combine the two models' Wilson intervals) and two-sided Fisher exact tests. A difference is statistically significant when p < 0.05 and its 95% confidence interval does not include zero. Significance is judged from the confidence interval of the difference, not from whether the confidence intervals of the two models overlap. Two intervals can overlap slightly while the difference is still significant.

**Task success**

| Comparison | Difference | p-value | 95% CI |
| --- | ---: | ---: | --- |
| ACT + TCReg vs ACT | +24 pp | 0.001 | +10.2 to +36.6 pp |
| ACT + VCReg vs ACT | +7 pp | 0.389 | −6.6 to +20.2 pp |
| ACT + TCReg vs ACT + VCReg | +17 pp | 0.023 | +3.2 to +29.9 pp |

**First-grasp success**

| Comparison | Difference | p-value | 95% CI |
| --- | ---: | ---: | --- |
| ACT + TCReg vs ACT | +30 pp | < 0.001 | +16.4 to +42.1 pp |
| ACT + VCReg vs ACT | +11 pp | 0.134 | −2.1 to +23.6 pp |
| ACT + TCReg vs ACT + VCReg | +19 pp | 0.011 | +5.1 to +31.9 pp |

- **Improvement over the baseline (ACT + TCReg vs ACT)**
    - Task success +24 and first-grasp success +30 percentage points, both significant.
    - ACT + TCReg was higher than ACT in 8 of the 10 rounds for task success and in 9 of 10 for first grasp.
- **Projector and VCReg alone (ACT + VCReg vs ACT)**
    - +7 and +11 percentage points; not significant, as both confidence intervals include zero.
- **Effect of the TC loss (ACT + TCReg vs ACT + VCReg)**
    - +17 and +19 percentage points, both significant.
    - ACT + TCReg was higher in 8 of the 10 rounds on both measures.

### 4.3 Results by start position

Success rates over 20 trials per model and position.

| Measure | Model | P1 | P2 | P3 | P4 | P5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Task success | ACT | 55% | 25% | 30% | 35% | 45% |
| | ACT + VCReg | 40% | 55% | 40% | 20% | 70% |
| | ACT + TCReg | 75% | 40% | 90% | 70% | 35% |
| First-grasp success | ACT | 60% | 25% | 15% | 10% | 30% |
| | ACT + VCReg | 40% | 50% | 30% | 10% | 65% |
| | ACT + TCReg | 75% | 40% | 75% | 65% | 35% |

- **Limits of this breakdown**
    - With only 20 trials per cell, the 95% confidence intervals are roughly ±20 percentage points wide, so no conclusion can be drawn from a single position.
- **Consistency against ACT**
    - ACT + TCReg was higher than ACT at all five positions for first-grasp success and at four of five (all but P5) for task success.
    - The overall gain does not come from a single position.
    - The largest gaps were at P3 and P4 (first grasp: 15% vs 75% at P3, 10% vs 65% at P4).
- **Against ACT + VCReg**
    - ACT + VCReg was higher than ACT + TCReg at P2 and P5. P5 was the weakest position for ACT + TCReg (task success 35%, against 70% for ACT + VCReg).

**One trial per start position (ACT + TCReg)**

- The clips below are examples of how the policy moves at each position.
- They are the camera views of the first five trials of block b01 (round 1), which visit P1 → P5 in order; four of the five succeeded.

| P1 (T093, success) | P2 (T041, failure) | P3 (T162, success) | P4 (T009, success) | P5 (T151, success) |
| --- | --- | --- | --- | --- |
| <img src="figures/T093_top.gif" alt="ACT + TCReg at P1, successful trial T093" width="180"> | <img src="figures/T041_top.gif" alt="ACT + TCReg at P2, failed trial T041" width="180"> | <img src="figures/T162_top.gif" alt="ACT + TCReg at P3, successful trial T162" width="180"> | <img src="figures/T009_top.gif" alt="ACT + TCReg at P4, successful trial T009" width="180"> | <img src="figures/T151_top.gif" alt="ACT + TCReg at P5, successful trial T151" width="180"> |

**Same start position (P4), one trial per model**

- Example clips of each model's first trial at P4 in its first block (round 1).

| ACT (T024, failure) | ACT + VCReg (T225, failure) | ACT + TCReg (T009, success) |
| --- | --- | --- |
| <img src="figures/T024_top.gif" alt="ACT at P4, failed trial T024" width="260"> | <img src="figures/T225_top.gif" alt="ACT + VCReg at P4, failed trial T225" width="260"> | <img src="figures/T009_top.gif" alt="ACT + TCReg at P4, successful trial T009" width="260"> |

**Failure of ACT + TCReg at P5**

The first failed trial of ACT + TCReg at P5 (T192).

<p align="center">
  <img src="figures/T192_top.gif" alt="ACT + TCReg at P5, failed trial T192" width="260">
</p>

## 5. Robustness

The tests in Section 4 treat the 300 trials as independent. In a real-robot evaluation, trials cannot be made fully independent. The 10 trials of a block ran consecutively with one model, typically within 5–9 minutes, and so partly share conditions such as lighting, motor temperature and small differences in object placement. The estimated differences are unaffected, but a trial-level analysis can then compute confidence intervals that are narrower than they should be.

As a complement to Section 4, the comparisons were therefore also made with each block as one data point. This is a conservative check that does not depend on how similar the trials within a block are.

### 5.1 Variation between blocks

First-grasp successes per block (out of 10). R1–R10 are rounds 1–10.

| Model | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | Mean | SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACT | 2 | 7 | 1 | 3 | 2 | 0 | 0 | 3 | 4 | 6 | 2.8 | 2.3 |
| ACT + VCReg | 2 | 6 | 4 | 4 | 5 | 0 | 7 | 2 | 4 | 5 | 3.9 | 2.1 |
| ACT + TCReg | 5 | 2 | 5 | 6 | 8 | 3 | 4 | 7 | 8 | 10 | 5.8 | 2.5 |

The success count varies somewhat from block to block. In round 6, for example, all three models scored low (0–3). This block-to-block variation is why a block-level analysis is needed (its size is in `eval300/results/extra_stats_output.txt`). Despite this variation, ACT + TCReg succeeded more often than ACT in 9 of the 10 rounds.

### 5.2 Comparisons accounting for block variation

An additional comparison was made with each block's success rate as one data point (30 blocks). The analysis follows the design, in which every round contains each model once in random order: a linear model with model and round as factors removes the conditions that the three blocks of a round share, and compares the models within rounds. The remaining block-to-block variation sets the confidence intervals (18 degrees of freedom). The estimated differences are the same as in Section 4.

**Task success**

| Comparison | Difference | p-value | 95% CI |
| --- | ---: | ---: | --- |
| ACT + TCReg vs ACT | +24 pp | 0.016 | +5.0 to +43.0 pp |
| ACT + VCReg vs ACT | +7 pp | 0.45 | −12.0 to +26.0 pp |
| ACT + TCReg vs ACT + VCReg | +17 pp | 0.076 | −2.0 to +36.0 pp |

**First-grasp success**

| Comparison | Difference | p-value | 95% CI |
| --- | ---: | ---: | --- |
| ACT + TCReg vs ACT | +30 pp | 0.004 | +10.9 to +49.1 pp |
| ACT + VCReg vs ACT | +11 pp | 0.24 | −8.1 to +30.1 pp |
| ACT + TCReg vs ACT + VCReg | +19 pp | 0.051 | −0.1 to +38.1 pp |

Other analyses (a block-variation-adjusted test, a GEE clustered by block and tests on the 10 per-round differences) gave similar results and are included in `eval300/results/extra_stats_output.txt`.

### 5.3 Interpretation

- **ACT + TCReg vs ACT**
    - Significant under both analyses.
    - With the same data, adding TC to the encoder improved the ACT baseline.
- **ACT + VCReg vs ACT**
    - The difference cannot be called statistically significant.
- **ACT + TCReg vs ACT + VCReg (the effect of the TC loss)**
    - The estimated differences are the same under both analyses (+17 and +19 percentage points), and ACT + TCReg was higher in 8 of 10 rounds.
    - They are statistically significant in the trial-level analysis (Section 4).
    - In the more conservative block-level analysis, the estimates are the same but the confidence intervals widen to include zero (p = 0.076 and 0.051).
    - The data point to a positive effect of the TC loss; a more precise estimate would require more blocks.

## 6. Limitations

- **Scope**
    - Experiments on other tasks, larger datasets, other policy architectures and more seeds are needed.
- **Training cost**
    - TC needs a temporal window of latents, so the auxiliary losses (in both ACT + VCReg and ACT + TCReg) are computed on 8-frame image clips around the sampled frames.
    - Every training step therefore loads these clips and encodes 4 clips × 8 frames × 2 cameras = 64 images in addition to the 16 images of the behavior-cloning batch.
    - This makes training about three times slower (Section 2.4), while inference cost is unchanged.
