# SO-101에서의 ACT + Temporal Context Regularization

[English](README.md) | [보고서](REPORT.ko.md)

- Temporal Context Regularization(TCReg)은 오프라인 trajectory의 temporal context를 사용하여 latent space를 정규화하는 self-supervised learning 방법
- Latent world model에서 context를 고려한 인코더를 만들기 위해 제안됨([paper](https://dcollection.korea.ac.kr/srch/srchDetail/000000319647), [code](https://github.com/swsvv/temporal-context-wm))
- 이 프로젝트는 모방 학습 policy인 Action Chunking with Transformers(ACT)[(Zhao et al., 2023)](https://arxiv.org/pdf/2304.13705)의 이미지 인코더에 TCReg를 추가하고 실제 SO-101 로봇 팔로 Pick-and-place 작업에서 성능을 평가함

## TL;DR

- **ACT 인코더의 표현 학습 방법을 개선하여 Pick-and-place 성능을 향상시킴**
    - 오프라인 trajectory의 context 정보를 포함하여 인코더로 latent space를 만드는 방법(TCReg)을 SO-101에 적용
    - 지우개를 집어서 바구니에 넣는 Pick-and-place 작업에서 학습 및 평가
- **기존 연구의 인코더 정규화 방법을 실제 로봇 policy로 확장**
    - 기존 논문에서 제안한 인코더 정규화 방법(TCReg)을 실제 로봇의 모방 학습 policy(ACT)에 맞게 수정
    - 실제 로봇 시연 데이터로 학습했으며, 기존 연구와 모델 구조 및 환경이 달라도 TCReg로 성능이 향상됨을 확인
- **동일한 학습데이터를 사용**
    - 실험에 사용한 세 모델(ACT, ACT + VCReg, ACT + TCReg)은 같은 teleoperation 시연 50개, 같은 구조, 같은 추론 방법 사용
    - TCReg는 이미지 인코더에 auxiliary loss만 추가했고, 같은 데이터로 더 높은 성공률을 보임
- **블라인드 평가(300회) 및 통계 분석**
    - 모델 성능을 공정하게 평가하고 결과의 통계적 엄밀성을 높이기 위해 블라인드 절차로 세 모델을 각각 100회씩 총 300회 평가
    - ACT + TCReg는 작업 성공률을 38%에서 62%로 높임(+24%p, p = 0.001)
- **비용**
    - 현재 시점으로부터 주변 context를 학습하기 위해 인접 프레임을 사용하여 학습 시간은 약 3배로 늘어나나, 추론 과정은 기존과 동일하여 추론 비용은 변하지 않음
    - 평가 중 CPU에서 잰 action chunk 추론 시간은 세 모델 모두 약 290 ms(중앙값) ([보고서 2.5절](REPORT.ko.md#25-추론))

## 실험 내용

- 방법
    - 기존에 제안한 TCReg를 ACT에 맞게 수정
    - 작은 지우개의 위치 정보가 사라지지 않도록 인코더 출력에 프로젝터를 두고, 그 위에 TC loss 적용
- 코드
    - LeRobot policy 플러그인 `act_tc`로 구현
    - LeRobot을 고치지 않으며, 학습된 policy는 기존 코드에 변경 없이 ACT 추론 경로로 사용
- 데이터
    - SO-101에 카메라 두 대(손목, 위)를 설치하고 teleoperation 시연 50개 녹화
- 평가
    - 블라인드 평가 절차를 설계하고 300회 평가 진행
    - 모델 실행 순서를 무작위로 정하고, 모든 시행을 두 판정자가 각각 독립적으로 판정하며, 모든 실행 기록 보관([보고서 3절](REPORT.ko.md#3-평가-절차))
- 분석
    - 모델 간 차이의 통계적 유의성을 신뢰구간과 p-value로 검정

## Temporal Context Regularization

<p align="center">
  <img src="figures/arch_tcreg.png" alt="Temporal Context Regularization 구조" width="760">
  <br>
  <b>그림 1. Temporal Context Regularization(TCReg)</b>
</p>

- **오른쪽**: TCReg가 처음 제안된 구조. 인코더가 관측 $`o_t`$를 latent $`z_t`$로 바꾸고, 예측기가 $`z_t`$와 행동 $`a_t`$로 다음 latent를 예측하며(L2 loss), VC loss와 TC loss가 $`z_t`$를 정규화
- **왼쪽**: TC loss. latent의 윈도우마다 가려진 위치(회색)를 Context Encoder(작은 Transformer)가 나머지 위치로부터 예측하고(context loss), 연속한 두 윈도우의 출력 $`c_t`$와 $`c_{t+1}`$이 서로 가깝도록 함(temporal loss)
- **수정사항**: ACT + TCReg에서는 예측기와 L2 loss 대신 ACT policy와 behavior cloning loss가 쓰이고, 윈도우는 그림의 $`k = 2`$가 아니라 $`k = 3`$이며, loss는 인코더 출력 위의 공간 프로젝터에 적용

## ACT + TCReg 동작 방식

- 아래 그림: TCReg를 ACT에 붙인 방식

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

- 윗줄이 ACT이며, 평소처럼 behavior cloning loss로 학습(**추론 때는 이 부분만 실행**)
- 학습 중에는 같은 인코더가 각 샘플 주변의 8 프레임도 인코딩
- 프로젝터가 이 프레임들을 latent로 바꾸고, 그 위의 TC loss와 VC loss가 인코더까지 역전파(TCReg 상자 안의 loss는 그림 1)
- **프로젝터와 TCReg 모듈은 학습 후 제거**

## 실험 구성

| 요소   | 내용                                                                                                       |
| ------ | ---------------------------------------------------------------------------------------------------------- |
| 로봇   | SO-101 팔, 위쪽(`top`)과 손목(`wrist`) 카메라, 640×480, 30 fps                                             |
| 작업   | 다섯 시작 위치 중 하나에 놓인 지우개를 집어 고정된 바구니에 넣기                                           |
| 데이터 | teleoperation 시연 50개                                                                                    |
| 평가   | 시행 전에 실행 순서를 무작위로 정해 고정, 모델 이름 숨김, 모든 시행을 운영자와 두 번째 판정자(영상)가 판정 |

<p align="center">
  <img src="figures/act-tc-start-positions.png" alt="위 카메라로 본 책상. 다섯 시작 위치 P1–P5의 지우개와 바구니" width="560">
  <br>
  <b>그림 2. 시작 위치 P1–P5 (각 시행 위치 합성 화면)</b>
</p>

- 세 모델은 ACT 구조, ImageNet으로 사전 학습된 ResNet18 인코더, 추론 경로 공유

| 모델        | 추가한 것                                                                                              |
| ----------- | ------------------------------------------------------------------------------------------------------ |
| ACT         | 없음(베이스라인)                                                                                       |
| ACT + VCReg | 인코더 위 프로젝터와 VICReg 분산 및 공분산 항([Bardes et al., 2022](https://arxiv.org/abs/2105.04906)) |
| ACT + TCReg | ACT + VCReg에 같은 프로젝터 위의 TC loss                                                               |

## 결과

### 지표

- 작업 성공: 시행이 끝났을 때 지우개가 바구니 안에 있고 그리퍼가 놓은 상태이면 성공
- 지표 정의와 보조 지표는 [보고서 3.3절](REPORT.ko.md#33-평가-지표) 참고

<p align="center">
  <img src="figures/act-tc-task-success.png" alt="세 모델의 작업 성공률" width="360">
  <br>
  <b>그림 3. 세 모델의 작업 성공률</b>
</p>

- 막대 하나는 실제 로봇 100회 결과이고 오차 막대는 Wilson 95% 신뢰구간
- ACT + TCReg가 가장 높음

| 모델            | 작업 성공 (95% CI)   |
| --------------- | -------------------- |
| ACT             | 38% (29.1–47.8%)     |
| ACT + VCReg     | 45% (35.6–54.8%)     |
| **ACT + TCReg** | **62%** (52.2–70.9%) |

### 모델 간 차이

| 비교                       |      차이 |   p-value | 95% CI          |
| -------------------------- | --------: | --------: | --------------- |
| ACT + TCReg 대 ACT         | **+24%p** | **0.001** | +10.2 ~ +36.6%p |
| ACT + VCReg 대 ACT         |      +7%p |     0.389 | −6.6 ~ +20.2%p  |
| ACT + TCReg 대 ACT + VCReg |     +17%p |     0.023 | +3.2 ~ +29.9%p  |

- 차이는 %p 단위. 300회 전체에 대한 Newcombe 95% 신뢰구간과 양측 Fisher 정확 검정
- p < 0.05이고 차이의 신뢰구간이 0을 포함하지 않으면 유의
- 같은 비교에 대한 추가 분석은 [보고서 5절](REPORT.ko.md#5-강건성) 참고

## 시연 영상

https://github.com/user-attachments/assets/80fb278a-785e-4ea6-b406-453f5d73f962

<p align="center">
  <b>영상 1. ACT + TCReg의 성공 시행 (시작 위치 P1)</b>
</p>

- 위 및 손목 카메라 화면 (실제 속도)
- 시작 위치별 결과와 세 모델의 시행 예시, ACT + TCReg의 실패 예시는 [보고서 4.3절](REPORT.ko.md#43-시작-위치별-결과) 참고

## 모델

- 평가한 체크포인트 세 개는 Hugging Face Hub에 있음
- ACT + VCReg와 ACT + TCReg를 불러오려면 `act_tc` 플러그인(`pip install ./lerobot_policy_act_tc`) 필요

| 모델        | 체크포인트                                                                                                                                    |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| ACT         | [swsvv/act_so101_eraser_basket_3090](https://huggingface.co/swsvv/act_so101_eraser_basket_3090/tree/8a62595c323fae1657ae1d4d5f05b75d35c37a30) |
| ACT + VCReg | [swsvv/act_tc_so101_eraser_basket_R](https://huggingface.co/swsvv/act_tc_so101_eraser_basket_R/tree/713fee5f0e4f5dd0f6b02f812adf642ccfad3aac) |
| ACT + TCReg | [swsvv/act_tc_so101_eraser_basket_C](https://huggingface.co/swsvv/act_tc_so101_eraser_basket_C/tree/6c6d90585d8ebc7cb598a180889b2ac784ecd74d) |


## 명령어

### 학습

- 세 모델 모두 LeRobot `afbf3f14`(v0.6.2)의 `lerobot-train`으로 RTX 3090 한 대에서 학습
- ACT + VCReg와 ACT + TCReg는 `lerobot_policy_act_tc/`의 `act_tc` 플러그인 사용
- 설치하면 LeRobot이 자동으로 등록
- 데이터셋(시연 50개): [swsvv/so101_eraser_basket](https://huggingface.co/datasets/swsvv/so101_eraser_basket)
- 시드는 LeRobot 기본값(1000)이고, 나머지 설정은 모두 플러그인 기본값

```bash
pip install "lerobot[training] @ git+https://github.com/huggingface/lerobot.git@afbf3f14"
pip install ./lerobot_policy_act_tc
DATASET=swsvv/so101_eraser_basket

# ACT
lerobot-train --dataset.repo_id=$DATASET --policy.type=act \
  --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --steps=50000 --output_dir=outputs/train/act

# ACT + VCReg (TC loss 끔)
lerobot-train --dataset.repo_id=$DATASET --policy.type=act_tc --policy.lambda_tc=0 \
  --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --steps=50000 --output_dir=outputs/train/act_vcreg

# ACT + TCReg
lerobot-train --dataset.repo_id=$DATASET --policy.type=act_tc --policy.lambda_tc=0.1 \
  --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --steps=50000 --output_dir=outputs/train/act_tcreg
```

### 실제 로봇 평가

- `eval300/eval300.py` 하나로 300회 평가를 단계별로 진행 (`eval300_en.py`는 메시지만 영어)
- 블록마다 `cmd_eval_rollout.sh`가 `lerobot-rollout`으로 policy를 10회 실행하고 영상 녹화
- 시행은 최대 40초, 리셋은 30초, 추론은 CPU에서 실행

```bash
python eval300/eval300.py setup     # 세 모델을 내려받고, 블록 실행 순서를 무작위로 정해 고정
python eval300/eval300.py next      # 다음 블록(10회) 실행. 30블록이 끝날 때까지 반복
python eval300/eval300.py log       # (다른 터미널) 운영자가 시행마다 성공 여부 입력
python eval300/eval300.py status    # 진행 상황 보기
python eval300/eval300.py sheets    # 두 번째 판정자용 판정 이미지 생성 (모델 정보 없이 무작위 ID)
python eval300/eval300.py analyze   # 모든 판정이 끝난 뒤 모델을 밝히고 결과 계산
```

- 시행 중 키:

| 키  | 동작                                              |
| --- | ------------------------------------------------- |
| →   | 성공 후 시행을 일찍 끝냄                          |
| ←   | 팔이 움직이기 전에 지우개를 잘못 놓은 시행을 버림 |
| Esc | 블록을 멈춤                                       |

### 분석

- 결과 그래프와 추가 분석은 `eval300/results/results_unblinded.csv` 하나로 다시 만들 수 있음

```bash
# 성공률 그래프 (그림 3)
uv run --no-project --with matplotlib python eval300/plot_results.py

# 보고서 5절의 추가 분석 (출력은 extra_stats_output.txt와 같음)
uv run --no-project --with scipy --with statsmodels --with pandas python eval300/extra_stats.py

# 보고서 2.5절의 모델별 CPU 루프 시간 (출력은 timing_output.txt와 같음)
python eval300/timing_stats.py
```

## 데이터 파일

- 모델 가중치는 Hugging Face Hub에 있음([모델](#모델) 참고)
- 경로는 이 문서 기준. 원본 파일과 스크립트는 실행 순서를 고정할 때 정한 한 글자 모델 라벨 사용: A = ACT, R = ACT + VCReg, C = ACT + TCReg

| 파일                                     | 내용                                                        |
| ---------------------------------------- | ----------------------------------------------------------- |
| `eval300/results/COMMITMENT.txt`         | 평가 전에 기록한 실행 순서의 SHA-256과 생성 시각            |
| `eval300/results/key/schedule.json`      | 블록 30개의 모델 순서와 모델 체크포인트. 고정한 해시와 일치 |
| `eval300/results/key/trial_ids.json`     | 무작위 판정 ID와 블록, 슬롯, 시작 위치의 대응               |
| `eval300/results/journal.csv`            | 실행 기록: 유효·폐기 시행, 블록 시작과 끝                   |
| `eval300/results/manual.csv`             | 운영자의 현장 판정                                          |
| `eval300/results/second_judge.csv`       | 두 번째 판정자가 contact sheet로 한 블라인드 판정             |
| `eval300/results/judge.csv`              | 불일치를 영상으로 해결한 최종 판정                          |
| `eval300/results/results_unblinded.csv`  | 시행당 한 줄: 모델, 라운드, 블록, 슬롯, 위치, 결과          |
| `eval300/results/analyze_output.txt`     | 시행 단위 분석의 출력 (`eval300.py analyze`)                |
| `eval300/results/analyze_output_en.txt`  | 같은 분석의 영어 출력 (`eval300_en.py analyze`)             |
| `eval300/results/extra_stats_output.txt` | 추가 분석(보고서 5절)의 출력                                |
| `eval300/results/timing_output.txt`      | 모델별 CPU 루프 시간(보고서 2.5절)의 출력                   |
| `eval300/results/logs/`                  | 블록별 LeRobot 롤아웃 로그, `timing_stats.py`가 읽음 (홈 디렉터리 경로는 `~`로 바꿈) |


## 라이선스

- [Apache License 2.0](LICENSE)
- `act_tc` 플러그인은 [LeRobot](https://github.com/huggingface/lerobot)(Apache 2.0) 위에 만들어짐
