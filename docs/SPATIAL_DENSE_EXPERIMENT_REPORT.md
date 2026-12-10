# LeWM 공간 표현 개선 실험 보고서

실험 시작일: 2026-11-28. 보고서 생성: 2026-11-29T01:22:32.763916+09:00. **현재 상태: 네 군 10,000 추가 update·Probe·고정 평가 완료.**

## 0. 목표

Memory Maze에서 초기 화면에 보인 공의 상대 위치 정보를 LeWM의 latent가 더 잘 표현하도록 만들고, 그 효과가 **실제 미래 화면을 입력하지 않는 1–50-step 예측**에서도 유지되는지 확인한다.

직접 바꾸는 대상은 장기 기억 저장소가 아니라 **Encoder의 공간 특징 학습과 latent 생성 방식**이다. 초기 위치 판독만 좋아진 경우와 장기 예측까지 좋아진 경우를 구분한다. 공의 위치 오차가 낮아져도 곧바로 과거 경험의 인과적 기억 효과가 증명되는 것은 아니다.

## 1. 실험 구성

### 비교군

| 비교군 | CLS+4구역 평균 결합 | Dense 보조 학습 | 초기 가중치 | 추가 update |
|---|---|---|---|---|
| Control | 없음 | 없음 | 기존 Maze baseline 동일 checkpoint | 10,000 |
| A | 있음 | 없음 | 동일 | 10,000 |
| B | 없음 | 있음 | 동일 | 10,000 |
| C | 있음 | 있음 | 동일 | 10,000 |

기존 공개 baseline은 추가 학습하지 않은 참고값으로 함께 제시한다. 방법의 효과를 판단하는 직접 비교는 **Control 대 A/B/C**다. 기존 baseline과만 비교하면 공간 표현 변경과 단순 추가 학습의 효과가 섞이기 때문이다.

각 군의 10,000 update는 기존 선택 checkpoint 이후의 **추가 학습량**이다. Batch 16이므로 군당 window를 160,000번 추출한다. 서로 다른 window가 정확히 160,000개라는 뜻은 아니다. 같은 window가 다시 뽑힐 수 있다. 네 군 합계는 40,000 추가 update다.

### 기존 LeWM 학습 흐름

한 window에는 연속된 실제 화면 4장과 전이 action 3개가 있다. 예를 들어:

```text
실제 화면: image[20], image[21], image[22], image[23]
전이 action: action[21], action[22], action[23]
             20→21       21→22       22→23

Encoder: 화면 4장 → 실제 latent z20, z21, z22, z23
Predictor 입력: [z20,z21,z22] + 대응 action
Predictor 출력: [예측 z21, 예측 z22, 예측 z23]
비교 정답:     [실제 z21, 실제 z22, 실제 z23]
```

Causal attention 때문에 z21 예측은 z20까지, z22 예측은 z21까지, z23 예측은 z22까지의 문맥을 참고한다. 학습 중에는 문맥에 실제 화면에서 얻은 latent를 사용한다. 세 위치의 prediction MSE를 평균하고 SIGReg를 더해 Encoder와 Predictor를 공동 갱신한다. 공 좌표는 LeWM의 학습 정답으로 사용하지 않는다.

Batch 16은 이러한 window 16개를 묶어 한 번 update한다는 뜻이다. Episode 16개를 통째로 넣는다는 뜻이 아니다.

### A: 공간 구역 정보를 latent에 추가

```text
224×224 RGB → 기존 ViT-Tiny
              ├ CLS 1개: [192]
              └ Patch 256개: [16,16,192]
                    ↓ 좌상·우상·좌하·우하 분할
                 각 8×8 patch 평균 → 4×[192]
              ↓ CLS와 결합
             [960] → 새 Linear [192] → 기존 Projection → latent [192]
```

전체 CLS 정보에 대략적인 공간 구분을 보태는 것이 가설이다. 처음에는 새 Linear가 CLS만 그대로 통과시키고 구역 정보의 영향은 0이 되도록 설정한다. 따라서 학습 전 출력은 기존 모델과 일치한다. 이후 구역 가중치를 학습한다.

평균을 내면 작은 공 정보가 배경에 묻히거나 구역 내부의 위치 정보가 손실될 수 있다. 개선을 전제하지 않고 A 단독 결과로 검증한다. 이 결합 방식은 프로젝트 설계이며 V-JEPA 2.1의 원래 아키텍처가 아니다.

### B: patch 특징 예측 보조 학습

기존 LeWM 학습과 별개로 **window의 index 2 화면 한 장**에 다음 학습을 추가한다. 예시에서는 image[22]다. 기존 main 학습은 여전히 네 장 모두 사용한다.

```text
image[22] → patch 생성·위치 embedding
              ↓ 일부 patch token 제거
           보이는 token + CLS만 공유 Student ViT에 입력
              ↓ context feature
           context feature + 위치별 mask token
              ↓ 별도 소형 Patch Predictor
           patch feature 예측

동일한 원본 image[22] → EMA Teacher ViT
              ↓ 가리지 않은 원본의 patch feature 정답

예측 feature와 Teacher feature 비교
  · 가려진 위치: Masked L1
  · 보이는 위치: 거리 가중 Context L1
```

Masked 위치를 맞추려면 주변의 관계를 배우도록 유도하고, 보이는 위치에도 loss를 적용해 해당 위치의 feature를 보존하도록 유도한다. Context 가중치는 가까운 masked 위치까지 거리의 역제곱근을 사용한다. 이 정답은 RGB나 공 좌표가 아니라 **Teacher가 만든 특징 벡터**다.

Teacher에는 gradient를 전달하지 않고 Student의 가중치를 EMA로 천천히 반영한다. 보조 loss의 gradient는 Student ViT와 Patch Predictor에 전달한다. Main의 미래 latent 예측기는 기존 방식으로 학습하며, Patch Predictor가 action에 따른 미래 상태를 예측하는 것은 아니다.

공식 V-JEPA 2.1의 이미지용 mask recipe를 따른다. 면적 비율 .15·종횡비 .75–1.5의 block 10개를 겹쳐 배치한다. 겹침에 따라 가리는 전체 비율은 달라진다. Batch에서는 context/target token 길이를 각각 최소 길이에 맞추는 공식 규약을 따른다. 고정 50% random mask가 아니다.

Patch Predictor는 2-layer·width 192·heads 3·FFN 768이다. 기존 LeWM에 연결하는 소형 적용안이며, 원문의 전체 모델·동영상 학습·Deep Self-Supervision을 재현하지 않는다.

### C: 두 변경 결합

Main에서는 A의 구역 결합을 사용하고, 동일 Student ViT에는 B의 보조 학습을 적용한다. A와 B가 각각 유효한지, 결합했을 때 효과가 더해지거나 충돌하는지 확인한다.

### Loss와 갱신 순서

```text
Main loss = Future MSE + 0.09 × SIGReg
Dense loss = 0.1 × (Masked L1 + β × Weighted Context L1)
Total loss = Main loss + Dense loss  [B/C만 Dense 추가]

β: 첫 250 update 동안 0→0.5 선형 증가
Teacher EMA: 0.996×이전 Teacher + 0.004×갱신된 Student
```

Teacher는 초기 baseline 가중치 전이 후 Student에서 복사한다. 매 update에서 main·dense loss를 계산하고 합산해 역전파한 뒤 optimizer로 Student·Predictor 등을 갱신한다. 그 직후 Teacher EMA를 갱신한다. Validation과 추론에서는 Teacher를 갱신하지 않는다.

위 loss 계수와 소형 predictor는 프로젝트 설정이다. 공식 mask recipe를 따른다는 말이 모든 학습 계수까지 원문과 같다는 뜻은 아니다.

### 평가 흐름

1. 기존 model-validation 100 episode의 고정 window로 250 update마다 검증한다.
2. 기존 latent 분산 gate를 통과한 checkpoint 중 prediction MSE 최저를 선택한다. Auxiliary total loss로 checkpoint를 고르지 않는다.
3. 선택한 모델에서 Teacher·Patch Predictor를 제외한 추론 모델을 저장한다.
4. 각 평가 구간에서 초기 실제 화면 3장만 입력한다.
5. 기록된 미래 action을 주고 예측 latent를 다시 문맥에 넣으며 50-step 반복한다. 이후 실제 미래 화면·좌표·지도는 모델 입력으로 주지 않는다.
6. 각 모델에 대해 같은 구조·데이터·규칙의 ridge Probe를 새로 학습한다. Probe는 latent에서 공의 상대 좌표 두 성분을 읽는다.
7. Probe 입력은 step 0의 실제 관측 latent와 step 1–50의 예측 latent다. 각 시점의 `targets_vec[origin+step, object_id, :]`가 정답이다.
8. 별도의 관측 전용 Probe로 초기 공간 표현을 진단한다. Pooled Probe의 step 0 결과와 구분한다.

## 2. 변경·유지 항목과 이유

| 항목 | 처리 | 이유 |
|---|---|---|
| 초기 가중치 | 네 군 모두 기존 Maze baseline 동일 checkpoint | 출발점 차이 제거 |
| Spatial fusion | A/C만 추가 | 지역 특징 요약 효과 분리 |
| Dense 학습·Teacher | B/C만 추가, 학습 때만 사용 | 공간 특징 학습 효과 분리 |
| Encoder 본체 | 기존 ViT-Tiny 유지·공동 학습 | 큰 사전학습 모델 교체 효과 배제 |
| latent dimension | 192 유지 | 기존 Predictor·Probe 입력 크기 유지 |
| Action Predictor | 기존 구조 유지·공동 학습 | dynamics 아키텍처 변경 효과 배제 |
| Main loss·window | 기존 shifted 3개 target·MSE·SIGReg 유지 | 학습 목적 변경 최소화 |
| 학습량·batch | 각 10,000 추가 update·16 | 동일 자료 노출 예산 |
| 학습률 등 | 5e-5, weight decay .001, 기존 warmup/cosine, seed 42 | 기존 학습 설정 유지 |
| 전처리 | 2px 테두리 제거·224 RGB·기존 정규화 유지 | 입력 조건 차이 제거 |
| 데이터 | 기존 1,200 NPZ·고정 split 유지 | 데이터 확대 효과 배제 |
| 평가 | 같은 구간·action·상대 좌표·0–50 step | 비교 대상 일치 |
| Probe 가중치 | 모델별 새 학습, 동일 구조·λ 선택 규칙 | 모델마다 달라지는 latent 표현에 대응 |
| 추론 | Teacher·보조 Predictor 미사용 | rollout 계산에 보조 학습 비용을 추가하지 않음 |

Model train/val은 500/100 episode다. Probe 후보 train/val/test 300/100/200 중 기존 승인 구간 208/72/156을 그대로 사용한다. 데이터 원본·기존 가중치·기존 결과를 덮어쓰지 않는다.

네 군의 window sampler seed와 학습 노출 수를 맞춘다. 새 모듈 초기화와 auxiliary mask RNG가 main dropout·SIGReg 난수 흐름을 바꾸지 않도록 분리한다. Update 수가 같아도 B/C의 update당 계산량은 더 많으므로 시간·VRAM을 별도로 보고한다.

## 3. 결과

2026-11-29 실제 산출물 확인: Job 1559 정상 종료(exit 0), 전체 9시간 57분 43초. 네 군 모두 10,000 추가 update 완료, 군별 승인 구간 436개 rollout 성공·실패 0개. Probe train/val/test 208/72/156 동일. 내려받은 predictions.npz에서 episode·시점·물체·정답 일치 및 paired bootstrap 결과를 재계산해 원본과 일치함을 확인했다.

### 구현·사전 검증

- 로컬 전체 검증: **34 passed, 1 skipped**. 생략된 1개는 이 worktree에 별도 배치되지 않은 기존 Cube/data 자산을 요구하는 기존 통합 검증이다. 이번 신규 resume 통합 검증은 별도로 실행해 통과했다.
- 전용 신규 검증 5개: 구역 배치·초기 baseline 일치·mask 재현·Teacher/gradient·정확한 학습 재개·추론 저장/재로드 확인.
- 서버 RTX 4000 Ada에서 신규 검증 5개 통과.
- 서버 GPU 사전 점검 Job: 1558. 각 비교군 10 update 및 저장·재로드한 모델의 5-step 추론 검사 모두 통과. Job 정상 종료(4분 53초, exit 0).
- 별도 코드 검토에서 실행을 막는 중요한 결함은 발견되지 않음. 이것이 본 학습 안정성이나 위치 성능을 보장하지는 않는다.

### 실제 GPU 사전 점검 측정

| 비교군 | 추가 update | Peak allocated GPU 메모리 | 학습 루프 시간(검증·저장 포함) | 초기 model-val MSE |
|---|---|---|---|---|
| Control | 10 | 2.655 GiB | 15.19초 | 0.03302500 |
| A | 10 | 2.656 GiB | 15.14초 | 0.03302500 |
| B | 10 | 2.906 GiB | 15.56초 | 0.03302500 |
| C | 10 | 2.898 GiB | 15.98초 | 0.03302500 |

네 군의 초기 model-val latent 표준편차도 0.86524265로 일치했다. 이는 동일 baseline에서 출발하고 fusion의 초기 동작이 보존됨을 확인하는 측정이다. 10-update 종료 loss·MSE로 방법의 성능을 비교하지 않는다. GPU 메모리는 PyTorch peak allocated이며 GPU 전체 점유량과 다르다. 전체 Job에는 데이터 통계 계산·모델 로드·검증·저장 시간이 추가된다.

### 본 비교

| 지표 | Control | A | B | C |
|---|---|---|---|---|
| 완료 추가 update | 10000 | 10000 | 10000 | 10000 |
| 선택 checkpoint update | 8750 | 10000 | 8750 | 10000 |
| 1–50 평균 L2 | 2.7395 | 2.7578 | 2.7152 | 2.7637 |
| 20–50 평균 L2 | 3.1385 | 3.1784 | 3.1067 | 3.1926 |
| 50-step L2 | 4.1631 | 4.2826 | 4.1087 | 4.2651 |
| 관측 전용 Probe L2 | 0.8371 | 0.8374 | 0.8252 | 0.8209 |
| 학습 루프 시간(초) | 8734.1 | 8765.8 | 8937.9 | 8635.4 |
| Peak GPU allocated(GiB) | 2.655 | 2.656 | 2.937 | 2.927 |

| 비교 | 1–50 L2 차이 | Episode bootstrap 95% 구간 |
|---|---|---|
| A−Control | 0.0184 | [-0.0621, 0.0939] |
| B−Control | -0.0242 | [-0.0514, 0.0046] |
| C−Control | 0.0242 | [-0.0587, 0.1006] |

차이는 candidate−Control이며 음수가 개선이다. 단위는 grid cell의 상대 좌표 L2다. 시간은 학습 루프이며 데이터 준비·rollout·Probe 시간을 포함하지 않는다.

![0–50-step 위치 오차](figures/vjepa-seed42-comparison.png)

## 4. 결과 해석

- A: 관측된 평균 오차 증가(+0.0184). 구간이 0을 포함해 방향의 불확실성이 남는다.
- B: 관측된 평균 오차 감소(-0.0242). 구간이 0을 포함해 방향의 불확실성이 남는다.
- C: 관측된 평균 오차 증가(+0.0242). 구간이 0을 포함해 방향의 불확실성이 남는다.

위 구간은 고정 초기 가중치·단일 seed·고정 test cohort의 episode 변동을 나타낸다. 학습 seed 변동이나 인과적 기억 개선까지 입증하지 않는다.

이번 결과의 핵심은 다음과 같다.

- B의 1–50 오차 감소는 Control 대비 약 0.88%, 50-step 감소는 약 1.31%다. 두 차이의 95% bootstrap 구간은 모두 0을 포함한다. 개선 후보이지 확정적인 향상 결과가 아니다.
- A/C는 평균 장기 오차가 높았지만 차이의 구간도 0을 포함하므로 악화 원인을 평균 pooling이라고 확정할 수 없다.
- C의 관측 전용 Probe 오차는 새 네 군 중 가장 낮지만 장기 오차는 Control보다 높다. 초기 판독과 장기 예측의 개선이 자동으로 연결되지 않았다.
- 기존 추가 학습 전 공개 baseline의 관측 진단 L2는 0.7937이었다. 이번 네 군은 모두 이 값보다 높아 Encoder의 절대적인 공간 표현 개선을 입증했다고 말할 수 없다.
- 기존 공개 baseline의 50-step L2 4.2822와 비교해도, Control 자체가 4.1631로 낮아졌다. B의 전체 차이를 Dense 학습의 효과로 돌리면 안 된다.

해석 시 유지할 구분은 다음과 같다.

- 관측 전용 Probe만 개선: 초기 공간 표현 판독은 개선됐지만 장기 예측 개선 근거는 부족하다.
- 1–50 및 20–50 오차도 개선: 공간 표현 변경이 open-loop 위치 판독에 도움이 됐다는 결과다.
- A 악화·B 개선: 단순 구역 평균이 정보를 손실했을 가능성을 검토하고 Dense 단독 효과를 우선 본다.
- C 악화: 두 변경의 효과가 자동으로 더해지지 않으며 결합 간섭을 검토한다.
- Dense L1만 감소: Teacher 특징을 잘 맞춘 것이며 위치·기억 개선을 의미하지 않는다.
- Model-val MSE만 감소: latent 축·분산이 모델마다 달라질 수 있으므로 군 간 MSE만으로 우열을 정하지 않는다.

단일 seed, 일부 공유 미로 배치, 미래 가시성 휴리스틱, 공이 계속 시야 밖인 구간만으로 구성하지 않은 기존 평가의 한계는 유지된다. Test는 과거 baseline에서 이미 확인한 고정 benchmark이며 새로운 blind test가 아니다. 과거에 공을 본 경험을 제거하는 인과적 기억 검증은 이번 범위가 아니다.

## 5. 다음 단계

1. 관측 전용 진단과 장기 오차를 함께 보고 이득의 위치를 구분한다.
2. 효과가 있는 설정은 공통 추가 seed로 반복해 학습 변동을 확인한다.
3. A가 악화하면 평균 pooling의 정보 손실을 검토한다. 학습형 pooling·네 장 Dense·계수 변경은 별도 실험으로 사전 정의한다.
4. 기존 한계인 공유 맵·미래 가시성 휴리스틱·인과적 기억 미검증을 유지해 보고한다.

## 재실행 및 산출물

학교 클러스터는 `jobsubmit`으로만 계산을 실행한다. 로그인 서버에서는 학습·전처리 계산을 실행하지 않는다. 새 작업 디렉터리에서 기존 baseline 데이터·결과를 읽고 새 run으로만 저장한다.

```bash
# baseline_root: 기존 baseline 프로젝트 절대경로
# out_root: 아직 사용하지 않은 새 결과 디렉터리 절대경로
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-00:30:00 \
  bash scripts/spatial_batch.sh smoke "$baseline_root" "$out_root/smoke"

# smoke 통과 후에만 실행
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 1-00:00:00 \
  bash scripts/spatial_batch.sh full "$baseline_root" "$out_root/full"
```

각 arm: `train/checkpoints/{best,last}.pt`, `train/training.jsonl`, `train/training_summary.json`, `inference.pt`, `latents/`, `probe/{probe.npz,metrics.json,predictions.npz}`, `observed_diagnostic/`. 전체 비교: `paired_comparison.json`, `comparison.png`, 자동 생성 `report.md`. 네 군 10,000-update 완료와 평가 성공을 확인한 경우에만 최종 보고서를 생성한다. 데이터 checksum 검증은 새 `preflight/`에만 저장한다.

## 근거

- 기존 결과·학습 설정: `docs/BASELINE500_RESULTS.md`, `configs/baseline500.json`.
- 상세 설계: `docs/superpowers/plans/2026-11-28-vjepa-spatial-dense.md`.
- V-JEPA 2.1: https://arxiv.org/abs/2603.14482
- 공식 이미지 mask 설정: https://github.com/facebookresearch/vjepa2/blob/main/configs/train_2_1/vitl16/pretrain-256px-16f.yaml
