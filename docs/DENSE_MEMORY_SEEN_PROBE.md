# DenseMemory: 장기 관측 정보 보존 실험

- 작성일: 2026-12-10
- 대상: Memory Maze / LeWM 기반 장기 기억 연구
- 주 실험: DenseMemory 10,000 updates (1K 중간 체크포인트 제외)
- 비교 모델: LeWM, R-LeWM-Motion, DenseMemory

## 1. 연구 목적 및 결론

초기 RGB에서 관측한 빨간 공의 정보가 미래 RGB 없이 50-step blind rollout을 수행한 뒤에도 latent에서 판독 가능한지 평가한다. DenseMemory는 H50 Seen Classification AUROC 0.6210 (episode bootstrap 95% CI 0.5666–0.6751)을 기록했다. 이는 chance level 0.5를 상회한다. LeWM 대비 +0.1270, R-LeWM-Motion 대비 +0.0986의 점추정치 개선이다. 모델 간 차이 자체의 유의성은 별도 paired bootstrap 확인 전까지 주장하지 않는다.

## 2. 모델 구조

DenseMemory는 팀의 V-JEPA-inspired dense auxiliary encoder(Dense B)와 R-LeWM-Motion을 결합한 모델이다. 공식 V-JEPA pretrained 모델을 사용한 것은 아니다.

```mermaid
flowchart LR
  RGB --> ViT
  ViT --> CLS
  ViT --> Patch[Patch tokens]
  Patch --> Pool[4x4 regional pooling]
  Pool --> Fusion[Linear fusion]
  CLS --> Add[Add]
  Fusion --> Add
  Add --> Proj[Projector 192D]
  Proj --> GRU[GRU 1024D]
  Action[Action embedding] --> GRU
  GRU --> Pred[Next latent 192D]
  GRU -. training only .-> Motion[Motion head]
  GRU -. training only .-> Memory[Patch feature + image xy head]
  ViT -. training only .-> Dense[Dense auxiliary loss / EMA teacher]
```

- Spatial fusion: ViT patch grid를 4×4 영역으로 평균 pooling한 뒤 flatten → linear projection → CLS에 더하고 projector를 통과시킨다. Fusion weight는 zero initialization.
- GRU: R-LeWM-Motion에서 warm-start한 1024-D recurrent state. 192-D latent와 action embedding을 이용하여 다음 state 및 latent를 예측한다.
- Patch memory supervision: 마지막 관측 RGB의 red-pixel heuristic으로 teacher patch feature의 가중 평균(192D) 및 normalized image-plane xy(2D)를 생성한다. 보이는 샘플에 대해 H1–H10 hidden에서 이 초기 target을 복원하도록 학습한다. 실제 공의 3D/maze GT 좌표는 이 loss에 사용하지 않는다. 빨간 벽 등 오검출 가능성이 있다.
- Motion supervision: 초기 관측 시점 대비 누적 이동 및 방향 변화. 학습 시에만 사용.
- Dense auxiliary: 팀의 spatial dense 구현을 이용한다. 추론에는 teacher 및 auxiliary head를 사용하지 않는다.

## 3. 학습 및 재현

| 항목 | 설정 |
|---|---|
| Seed | 42 |
| Updates / batch | 10,000 / 8 |
| 관측 / 예측 | RGB 3장 / 10-step blind training |
| Image size | 224 |
| Encoder/projector LR | 1e-5 |
| Other trainable parameters LR | 5e-5 |
| Optimizer | AdamW |
| Loss | prediction MSE + 0.09 SIGReg + 0.1 Motion + weighted Dense auxiliary + 0.1 Patch Memory |
| Initialization | Dense B encoder/projector + R-LeWM-Motion recurrent/motion weights |
| Split | model train 500, model val 100, probe train 300, probe val 100, test 200 episodes |
| Hardware | HUFS CS cluster RTX 4000 Ada |

학습 코드: `train_dense_memory.py`, `rlewm_dense_memory/model.py`. 필요 의존성: `memorymaze_lewm/spatial_dense.py`, `rlewm_belief_10step/` (Dense factory dispatch 포함), 기존 `memorymaze_lewm` 코드. 서버의 실제 수정본을 Git에 포함해야 한다.

필요한 초기 artifact (repository root 기준):

- `runs/rlewm_belief_motion_10step/checkpoints/best.pt`
- `artifacts/team_vjepa/dense_b/inference.pt`
- `runs/rlewm_belief_motion_10step/splits.json`
- split에 대응하는 Memory Maze NPZ 원본

```bash
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-04:00:00 \
  bash scripts/cluster_run.sh train_dense_memory.py \
  --batch-size 8 --updates 10000 --memory-weight 0.1 --save-every 1000 \
  --out runs/rlewm_dense_memory_10k_repro
```

원본 최종 체크포인트: `runs/rlewm_dense_memory_10k_v1/checkpoints/update_10000.pt`. 고정 update snapshot을 사용했다. 실제 config, provenance, checkpoint SHA256은 함께 공유하는 `results/dense_memory_10k/`의 기록 참조. 모델 및 데이터는 Git에 직접 올리지 않고 별도 팀 공유 저장소에 보관한다.

## 4. Seen Classification Probe 프로토콜

팀의 `memorymaze_lewm/seen_probe.py`를 사용한 독립 평가이다. Position Probe와 달리 좌표가 아니라 초기 공 관측 여부(이진)를 예측한다.

- 동일 manifest: `data/seen_manifest_auto.json`, SHA256 `628ec3c7cf5f710bd13180273bc2d4afb20859cbd628fe6de7e77c6a7545bade`.
- 자동 strict heuristic: 투영된 공 영역의 red pixels, 거리, FOV, line of sight. 사람이 검수한 정답은 아니다. 팀의 reviewed v2 manifest와 구분한다.
- 입력: 원본 RGB 3장 + past actions 2개 + 실제 미래 actions 50개. 미래 RGB, GT, label, episode ID는 모델에 입력하지 않음.
- label: 제공된 초기 RGB 중 공을 명확히 봤으면 1, 모두 비가시이면 0. 미래 관측 여부에 따라 변경하지 않는다.
- Frozen world model, 모델당 하나의 Linear(192,1) probe, H1–50 공통. Seen/Unseen 모두 학습에 사용 (classification). H0는 진단용.
- Adam lr 1e-3, 최대 2,000 epochs, L2 grid 1e-4~1.0, seed 42, threshold 0.5, validation class/episode-balanced BCE로 선택.
- 95% CI: source episode bootstrap 1,000회. 동일 episode 내 segment의 종속성을 고려한다.

| Split | Seen | Unseen | Total |
|---|---:|---:|---:|
| Probe Train | 300 | 300 | 600 |
| Probe Val | 100 | 100 | 200 |
| Test | 199 | 200 | 399 |

### 재현 명령 (HUFS CS cluster)

```bash
mkdir -p data
cp results/dense_memory_10k/seen_classification/manifest_auto.json data/seen_manifest_auto.json
# 모델별 GPU latent extraction
for model in lewm rlewm_motion dense_memory; do
  case "$model" in
    lewm) kind=lewm; ckpt=artifacts/baseline500_v2/inference.pt ;;
    rlewm_motion) kind=recurrent; ckpt=runs/rlewm_belief_motion_10step/checkpoints/best.pt ;;
    dense_memory) kind=recurrent; ckpt=runs/rlewm_dense_memory_10k_v1/checkpoints/update_10000.pt ;;
  esac
  jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-03:00:00 \
    bash scripts/cluster_run.sh extract_team_seen.py --model "$kind" \
    --checkpoint "$ckpt" --manifest data/seen_manifest_auto.json \
    --splits runs/rlewm_belief_motion_10step/splits.json \
    --out "runs/team_seen_repro/$model/latent" --device cuda
done
# 위 jobs 완료 후 CPU probe training
for model in lewm rlewm_motion dense_memory; do
  jobsubmit -c 3 -m 8G -t 0-02:00:00 python -m memorymaze_lewm.seen_probe train \
    --latents "runs/team_seen_repro/$model/latent" --out "runs/team_seen_repro/$model/probe"
done
# training 완료 후 CPU test evaluation
for model in lewm rlewm_motion dense_memory; do
  jobsubmit -c 3 -m 8G -t 0-01:00:00 python -m memorymaze_lewm.seen_probe evaluate \
    --latents "runs/team_seen_repro/$model/latent" --probe "runs/team_seen_repro/$model/probe/probe.pt" \
    --split test --out "runs/team_seen_repro/$model/eval"
done
# evaluation 완료 후 CPU comparison
jobsubmit -c 3 -m 8G -t 0-00:30:00 python -m memorymaze_lewm.seen_probe compare \
  --runs LeWM=runs/team_seen_repro/lewm/eval R-LeWM-Motion=runs/team_seen_repro/rlewm_motion/eval DenseMemory=runs/team_seen_repro/dense_memory/eval \
  --split test --out runs/team_seen_repro/comparison
```

CPU 명령은 해당 가상환경을 활성화한 상태를 전제로 한다. 클러스터에서 job 환경에 venv가 전달되지 않으면 `python`을 venv Python 절대경로로 바꾼다.

## 5. Test 결과

![Seen Classification 비교](../results/dense_memory_10k/seen_classification/comparison/compare_test.png)

### AUROC

| Horizon | LeWM | R-LeWM-Motion | DenseMemory |
|---|---:|---:|---:|
| H1 | 0.626859 | 0.649548 | 0.649296 |
| H10 | 0.489070 | 0.604472 | **0.654221** |
| H20 | 0.510879 | 0.546508 | **0.634271** |
| H30 | 0.493392 | 0.568116 | **0.608467** |
| H40 | 0.476683 | 0.555402 | **0.596181** |
| H50 | 0.494070 | 0.522412 | **0.621030** |
| H20/30/40/50 mean | 0.493756 | 0.548110 | **0.614987** |

### H50 및 장기 평균 confidence intervals

| Model | H50 AUROC (95% CI) | H50 BACC (95% CI) | Long AUROC (95% CI) |
|---|---|---|---|
| LeWM | 0.4941 [0.4383, 0.5484] | 0.5010 [0.4550, 0.5437] | 0.4938 [0.4538, 0.5329] |
| R-LeWM-Motion | 0.5224 [0.4669, 0.5814] | 0.5341 [0.4875, 0.5825] | 0.5481 [0.5122, 0.5832] |
| DenseMemory | **0.6210 [0.5666, 0.6751]** | **0.5792 [0.5316, 0.6275]** | **0.6150 [0.5693, 0.6628]** |

### 초기 대비 장기 AUROC 변화

| Model | H1–3 mean | H20/30/40/50 mean − H1–3 mean | 95% CI |
|---|---:|---:|---|
| LeWM | 0.6165 | -0.1227 | [-0.1813, -0.0647] |
| R-LeWM-Motion | 0.6456 | -0.0975 | [-0.1515, -0.0417] |
| DenseMemory | 0.6496 | -0.0346 | [-0.0864, 0.0170] |

DenseMemory의 감소가 유의하게 검출되지 않았다는 것은 성능 유지의 확증 또는 equivalence 증명이 아니다. 모델 간 감소량의 차이도 별도 paired 검정이 필요하다.

### H50 분류 상세

| Model | Recall | FPR | Seen mean score | Unseen mean score |
|---|---:|---:|---:|---:|
| LeWM | 0.391960 | 0.390000 | 0.494765 | 0.495599 |
| R-LeWM-Motion | 0.623116 | 0.555000 | 0.508106 | 0.506657 |
| DenseMemory | 0.668342 | 0.510000 | 0.519956 | 0.493270 |

## 6. 기존 Position Probe와의 관계 / 한계

- 이번 결과는 초기 관측 여부의 linear decodability를 지지한다. 정확한 위치 기억이나 실제 navigation 성능 개선을 직접 입증하지 않는다.
- 자연 Seen/Unseen은 서로 다른 관측 및 action sequence를 갖는다. action-only classification control 및 모델 간 paired episode bootstrap이 추가로 필요하다.
- 자동 가시성 heuristic의 오분류 가능성, 단일 학습 seed, 다수 horizon의 pointwise CI(다중 비교 보정 없음), warm-start 및 학습 설정 차이가 있다. Dense auxiliary, fusion, recurrent state, patch memory 각각의 인과적 기여는 ablation 필요.
- 별도로 진행 중인 Variable-prefix Natural Seen/Unseen Position Probe는 1–20 RGB, Seen-only train/val, Seen/Unseen test, 50-step rollout이다. 아직 결과를 이 문서의 확정 성과에 포함하지 않는다.

## 7. 공유 파일

`results/dense_memory_10k/`에는 서버에서 복사한 원본 provenance, split, hash, 모델별 probe config, validation/test CSV·JSON 및 PNG, 비교 결과를 보관한다. 경로는 실행 서버의 기록을 그대로 유지하므로 타 환경에서는 데이터 경로를 재설정해야 한다. 대형 latent NPZ, 학습 checkpoint는 별도 저장소로 공유한다.
