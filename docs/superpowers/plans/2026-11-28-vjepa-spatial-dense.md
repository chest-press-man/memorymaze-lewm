# LeWM Spatial Pooling 및 Dense Prediction 실험 계획

> **For agentic workers:** 실행 승인 후 `superpowers:executing-plans`로 순서대로 수행한다. 현재 문서는 검토안이며 구현·학습 실행을 승인한 기록이 아니다.

**Goal:** LeWM의 공간 표현을 보완하는 Spatial Pooling과 auxiliary Dense Prediction을 독립·결합 적용하고, 관측 위치 판독과 0–50-step open-loop 상대 위치 오차를 비교한다.

**Architecture:** 기존 ViT-Tiny와 action-conditioned Predictor를 유지한다. 선택적으로 CLS+4구역 patch 평균을 192차원으로 결합한다. Dense branch는 공유 Student ViT, 학습 전용 Patch Predictor, EMA Teacher ViT로 구성한다. Deep Self-Supervision은 제외한다.

**Tech Stack:** 기존 Python 3.11·PyTorch·Transformers·NumPy, 현재 dependency 조합 유지. 별도 V-JEPA 대형 모델과 가중치는 다운로드하지 않는다.

**Spec:** 사용자 제공 「LeWM 공간 표현 개선 실험 — V-JEPA 2.1 적용」 1–9절, 이 문서의 고정 설계와 검토할 선택 사항.

기준일: 2026-11-28. 코드 기준: 원격 main `8949d5b`. 작업 브랜치: `feat/vjepa-spatial-dense`. 기존 main·데이터·모델·결과는 보존한다.

## 1. 현재 상태와 이번 제출 범위

최신 baseline 문서·모델 인터페이스·학습 및 평가 코드를 확인하고 별도 작업 공간만 준비했다. 모델·학습 코드 변경, 새 실험 Job 제출, 새 학습은 수행하지 않았다. 이번 제출은 실행 방법·선택값·위험·통과 기준을 검토하기 위한 계획이다.

기존 baseline500-v2는 LeWM train/validation 500/100, 승인 Probe train/validation/test 208/72/156, 0–50 전체 step의 pooled ridge Probe를 사용한다. Cube 초기화에서 10,000 update 학습 후 model-val로 update 9,000을 선택했다. 기존 모델의 50-step test L2는 4.2822, 초기 관측 전용 진단 L2는 0.7937이다. 공통 pooled Probe의 0-step L2 1.9865와 관측 전용 진단을 혼동하지 않는다. 근거: `docs/BASELINE500_RESULTS.md`.

기존 데이터 확대 제안은 이번 범위에 넣지 않는다. 이미 확보한 1,200 NPZ와 고정 목록을 사용한다.

### 2026-11-28 선택 반영

- 선택 1 확정: 동일 Memory Maze baseline checkpoint에서 Control/A/B/C 추가 학습.
- 선택 2 확정: 기존 baseline 학습량과 동일하게 군당 **10,000 추가 update**, batch 16 유지.
- 선택 3 실행안: 사용자의 전체 실행 지시에 따라 앞서 권장한 window당 index 2 한 장을 사용한다. 실행 전 채팅에서 고지했다. Main의 4장 사용과 초기 관측 3장은 바꾸지 않는다.
- 선택 4 확정: random 50% 대신 공식 V-JEPA 2.1 **이미지 경로 block masking**을 따른다. 전체 V-JEPA 학습 recipe 재현을 뜻하지 않는다.
- 선택 5 확정: 제안한 α=.1, β 최대 .5/250 update warmup, EMA=.996 유지. 프로젝트 적용값이며 원문 계수라고 주장하지 않는다.

## 2. 고정 설계와 비교 조건

### Global Constraints

- 기존 latent dimension 192, action-conditioned Predictor 구조, LeWM prediction loss와 SIGReg 방식을 유지한다.
- 기존 Memory Maze split·normalizer·전처리·초기 3프레임·기록 action·0–50-step 평가를 유지한다.
- 초기 관측 이후 실제 미래 이미지 입력 금지. 실제 미래 RGB·공 좌표·지도는 rollout 모델에 전달하지 않는다.
- 학습의 실제 다음 화면은 LeWM 학습 정답과 해당 화면 자체의 auxiliary self-supervision에만 사용한다. 이 학습 경로를 추론 경로와 분리한다.
- 변경 A는 CLS와 4구역 평균 feature의 Concatenation+Projection이다. 프로젝트 적용안이며 V-JEPA 2.1의 원래 아키텍처라고 쓰지 않는다.
- 변경 B의 Dense loss는 masked/context patch prediction이고, Patch Predictor는 미래 action 예측기가 아니다.
- Teacher stop-gradient·EMA 갱신, Student 공유, Deep Self-Supervision 제외.
- 모델마다 같은 규칙의 Probe를 다시 학습한다. 기존 Probe 가중치를 개선 모델에 그대로 사용하지 않는다.
- 최종 test로 auxiliary 가중치·학습량·mask 비율·checkpoint를 선택하지 않는다.

### 비교군

| 구분 | Spatial Pooling | Dense Loss | 추가 학습 |
|---|---|---|---|
| 기존 공개 baseline 참조 | 없음 | 없음 | 없음; 기존 checkpoint 그대로 |
| Control | 없음 | 없음 | A/B/C와 같은 초기 checkpoint·update·window 추출 수 |
| A | 있음 | 없음 | Control과 동일 |
| B | 없음 | 있음 | Control과 동일 |
| C | 있음 | 있음 | Control과 동일 |

기존 baseline과만 비교하면 추가 학습 효과가 섞인다. 변경의 효과는 **Control 대 A/B/C**로 비교하고, 기존 공개 baseline과의 차이는 별도로 표시한다. Update 예산을 맞춰도 연산량은 Dense branch 때문에 다르므로 실제 시간·VRAM도 보고한다.

## 3. 변경 A의 연결 방법

224×224·patch 14 조건에서 ViT는 16×16 patch grid의 256개 patch token과 CLS를 출력한다. 각 token의 dimension은 192다.

```text
Student ViT 마지막 층
  CLS [192]
  Patch [16,16,192]
       → 좌상·우상·좌하·우하 각 8×8 평균 → 4×[192]
       → CLS와 concatenate → [960]
       → Spatial Fusion Linear(960→192)
       → 기존 LeWM projector 유지
       → latent [192]
```

기존 projector의 입력 폭을 바로 960으로 바꾸면 기존 첫 층 가중치를 그대로 쓸 수 없다. **권장안은 960→192 fusion을 앞에 추가하고 기존 projector를 보존**하는 것이다.

Fusion은 처음에 CLS 부분을 항등행렬, 4개 구역 부분을 0으로 초기화한다. 그러면 학습 전 eval 출력은 기존 baseline과 일치하고, 학습하면서 구역 가중치를 배울 수 있다. CLS 외의 정보가 학습으로 실제 사용되는지는 fusion의 region weight 변화와 Probe 결과로 확인한다. A가 기본 모델보다 parameter가 늘어나는 점은 별도로 기록한다.

Pooling의 목적은 256개 patch token을 그대로 Predictor에 넣지 않고, 기존 192차원 latent·Predictor 계약을 유지하며 대략적인 공간 구획 정보를 전달하는 것이다. 전체 patch를 하나로 평균하는 것보다 4구역은 위치 구분을 남기지만, 각 구역 내부의 정확한 위치는 평균으로 손실될 수 있다. 예를 들어 한 구역 64개 patch 중 공 특징이 한 patch에만 있다면 단순 평균에서 해당 성분의 직접 기여는 1/64로 줄 수 있다. 실제 ViT token은 attention으로 정보가 섞이므로 이는 희석 원리를 설명하는 예시이지 실제 공 정보의 감소율 측정값은 아니다.

이 손실을 average pooling 안에서 완전히 해결할 수 있다고 가정하지 않는다. CLS 보존·초기 baseline 일치로 연결 위험을 줄이고, A 단독/관측 전용 Probe/C 결합으로 효과를 확인한다. Dense loss도 작은 공의 정보 보존을 보장하지 않는다. A가 악화하고 B가 개선되면 pooling 없이 B를 사용할 수 있다. 학습형 attention pooling이나 구역 세분화는 이후 별도 변경 후보이며 이번 동의 없이 추가하지 않는다.

공간 구역은 patch의 원래 행·열 순서로 만들며 CLS는 구역 평균에서 제외한다. Patch grid가 정사각인지, 2×2 분할이 가능한지 검사하고 잘못된 입력은 즉시 거부한다.

## 4. 변경 B의 연결 방법

### Main branch

기존의 마스킹 없는 4-frame window를 Student ViT에 입력한다. Baseline과 같은 CLS 또는 A의 fusion을 거쳐 action-conditioned Predictor, prediction MSE, SIGReg를 계산한다. LeWM의 실제 target latent도 기존처럼 Student가 만들며, 이 main target 경로에 새 stop-gradient를 추가하지 않는다.

### Auxiliary branch

```text
같은 학습 window에서 선택한 원본 이미지
  → patch embedding + 원래 positional embedding
  → 선택한 patch tokens를 제거
  → 남은 context tokens만 공유 Student ViT에 입력
  → context features + 원래 위치의 mask tokens
  → Patch Predictor
  → masked 및 context 위치 feature 예측

같은 이미지의 마스킹 없는 버전
  → EMA Teacher ViT, no_grad, eval mode
  → 같은 위치의 마지막 층 patch feature를 target으로 사용
```

Mask는 공의 좌표·물체 ID·정답 segmentation을 사용하지 않고 생성한다. 단순히 이미지를 검정으로 칠하고 모든 token을 그대로 Encoder에 넣는 구현과, context tokens만 넣는 구현은 다르다. **사용자 설계에 맞춰 context-token 입력을 구현**하고 원래 positional index를 보존한다. HF ViT 기본 forward를 그대로 호출하는 것만으로 token 제거가 구현된다고 가정하지 않는다.

Teacher는 본 실험 초기 Student ViT 가중치를 복사한 뒤 gradient를 받지 않는다. 각 optimizer update가 끝난 뒤 encoder 가중치만 EMA로 갱신한다. Teacher에 pooling fusion·기존 projector·action Predictor는 포함하지 않는다. Teacher는 매 step 새로 초기화하지 않으며 validation/rollout 중에는 갱신하지 않는다.

### 권장 최초 설정

| 항목 | 권장 시작안 | 상태·이유 |
|---|---|---|
| Auxiliary 학습 이미지 | window당 index 2 한 장 | Main은 항상 4장. 권장 기본안으로 실행; 네 장 비교는 이번 범위 제외 |
| Mask 형태 | 공식 이미지 `img_mask`: block 10개, 각 면적 비율 .15, 종횡비 .75–1.5 | 사용자 선택 4 반영. 겹침이 있어 전체 mask 비율 150% 또는 50%라는 뜻이 아님 |
| Mask 세부 규약 | full_complement=false, max_keep=null, temporal_scale=[1,1], max_temporal_keep=1 | 공식 collator의 block 생성·겹침·context 선택 규칙을 확인하고 단위 검사. 기존 16×16 patch grid에 적용 |
| Patch Predictor | 2-layer Transformer, width 192, heads 3, FFN 768, dropout 0 | 별도 소형 학습 모듈; 원본 action Predictor는 유지 |
| Target | Teacher 최종 patch feature, CLS 제외 | Deep Self-Supervision 없음 |
| EMA coefficient | 0.996 | 프로젝트 시작값; 원논문 재현값으로 주장하지 않음 |
| Auxiliary weight α | 0.1 | 원래 LeWM loss에 더하는 전체 보조항 가중치 |
| Context weight β | 최대 0.5, 첫 250 update 선형 warmup | context 단순 복사·초기 간섭 억제 목적 |
| Context 거리 가중치 | 가장 가까운 masked patch까지 grid 거리의 역제곱근 | 가까운 보이는 patch를 강조. masked/context별 평균을 따로 계산 |

**실행안은 window당 한 장이다.** image[20:24] window에서 한 장 적용은 image[22]에만 Dense loss를 계산하고, 네 장 적용은 image[20], [21], [22], [23] 각각에 Dense loss를 계산해 평균한다. 네 장을 하나의 영상으로 묶는 temporal Dense 학습은 아니다. 학습 시 image[23] 사용은 가능하지만 rollout에서는 실제 미래 화면을 입력하지 않는다. 원문 이미지 block mask를 차용하며 소형 Predictor·loss 계수·기존 LeWM 연결은 프로젝트 적용안이다.

### 전체 loss

\[
L = L_{\mathrm{future}} + 0.09 L_{\mathrm{SIGReg}}
  + \alpha\left(L_{\mathrm{masked}} + \beta(t)L_{\mathrm{context,weighted}}\right)
\]

Future 항은 기존 MSE, auxiliary 두 항은 patch별 Teacher feature와의 L1 비교로 시작한다. Masked와 context loss를 각각 해당 token 수·feature dimension으로 평균해 mask 비율에 따른 스케일 변화를 줄인다. α, β, 거리 가중치의 정규화 방식과 teacher feature 정규화를 config·문서에 고정한다. 정답 feature는 Teacher ViT의 기존 최종 LayerNorm 출력을 쓰며 추가 정답 좌표 supervision은 하지 않는다.

위 α·β·EMA 시작값은 사용자 선택 5로 확정했다. 최종 test를 확인한 뒤 α·β를 조정하지 않는다.

## 5. 초기화와 추가 학습 예산

### 확정 선택

**Baseline500-v2의 동일 선택 checkpoint에서 Control/A/B/C를 모두 warm-start**한다. 동일한 baseline backbone·projector·action Predictor·action encoder를 복사하고 새 fusion·Patch Predictor만 명시적으로 초기화한다. Teacher는 전이 완료 후 Student에서 복사한다.

이것은 기존 baseline을 개선하는 **동일 예산 추가 학습 실험**이다. Cube부터 같은 총예산으로 새로 학습하는 실험과 혼합하지 않는다. 후자가 필요하면 별도 비교로 정의한다.

| 단계 | 예산 | 목적 | 통과 기준 |
|---|---|---|---|
| 코드 단위 검사 | GPU Job 전 | 구역·mask·gradient·EMA·계약 검증 | 해당 실패 테스트 통과 |
| GPU smoke | Control/A/B/C 각 5–10 update | 실행·저장·resume·export 확인 | finite loss/gradient·Student 갱신·Teacher no-grad·출력 재현 |
| 자원 측정 | 실제 batch 16, 50–100 update | 시간·VRAM·추가 loss 크기 | 배정 GPU 안에서 안정 실행, 읽기 병목 기록 |
| 본 비교 확정 | 각 10,000 추가 update, batch 16, seed 42 | 기존 baseline 학습량과 동일 예산의 추가 학습 | 각 군 160,000 window 추출·같은 선택 절차; 네 군 합계 40,000 추가 update |

10,000 update는 선택된 기존 baseline checkpoint(update 9,000)에서 시작하는 **추가 학습량**이다. 처음부터 총 10,000 update만 학습한다는 뜻이 아니다. 네 군 모두 같은 초기 모델에서 같은 추가 예산을 사용한다. 충분한 수렴이나 개선을 보장하는 값은 아니다. 원본 baseline 학습 Job은 10,000 update에 약 2시간 20분이었으나, 새 Dense branch 실행 시간을 그 값으로 확정하지 않는다. 네 군의 실제 시간·대기 시간을 측정한 뒤 Job 제한 시간을 정한다.

Batch 16이 B/C에서 안 맞으면 **모든 군을 같은 batch로 낮춰 새 비교 조건**을 만든다. Baseline batch 16과 Dense batch 8을 같은 조건처럼 비교하지 않는다. 현재 BatchNorm·SIGReg 때문에 gradient accumulation이 같은 batch를 자동 재현하지 않는다.

학습률 5e-5·weight decay .001·기존 warmup/cosine·FP32·SIGReg .09/1024·threads 3을 시작안으로 유지한다. 학습 budget 변경은 새 config/run으로 처리한다.

## 6. 데이터와 난수 통제

- model train/val 500/100, Probe 승인 목록 208/72/156을 그대로 사용하고 hash를 대조한다.
- 원본 RGB 전처리·action 정규화 통계·초기 관측·action·평가 좌표와 순서를 고정한다.
- window sampler는 각 군에 같은 seed/목록을 사용한다. auxiliary mask는 별도 RNG stream으로 만들어 main 샘플·SIGReg·dropout 난수를 바꾸지 않게 한다.
- 새 모듈 초기화가 공통 weight 초기화나 학습 시작 RNG를 조용히 바꾸지 않도록 초기화 후 상태를 맞춘다.
- model validation은 기존 100 episode의 고정 window를 사용한다. dense validation mask도 고정해 반복 진단한다.
- 과거에 이미 확인한 기존 test는 고정 비교 benchmark로 사용한다. 완전히 새 blind test라고 부르지 않는다.

## 7. 모델 선택과 평가

1. 각 군의 best는 기존 규칙인 **model-val prediction MSE + 초기 대비 latent 분산 gate**로 선택한다. α가 추가된 total loss로 B/C를 유리하게 선택하지 않는다.
2. 각 선택 checkpoint를 고정하고 0–50의 latent를 새로 추출한다. 0은 관측, 1–50은 예측이며 최종 실제 화면은 rollout 입력이 아니다.
3. 각 모델마다 동일한 Probe train·validation과 λ 후보로 단일 pooled ridge를 새로 학습한다. λ는 Probe-val로만 선택한다.
4. 초기 관측 latent만으로 별도 진단 Probe를 학습해 공간 정보의 선형 판독 개선을 확인한다. pooled Probe의 0-step 수치와 분리해 보고한다.
5. 설정과 후보 선택은 validation에서 종료한다. 모든 사전 정의된 군을 고정 test에서 평가하고 결과가 나쁜 군도 포함한다.

| 구분 | 지표 | 해석 |
|---|---|---|
| 주 지표 | 미래 1–50-step 전체의 episode 평균 위치 L2 | 전 구간 예측 판독 성능. 낮을수록 좋음 |
| 지정 보조 지표 | 50-step L2, 20–50-step 평균, 전체 step 오차 곡선 | 장기 쪽 변화와 trade-off |
| 표현 진단 | 관측 전용 Probe의 초기 위치 L2 | 초기 공간 표현의 판독 가능성 |
| 참조 | global train-mean·step-specific train-mean | 단순 경향보다 유용한지 |
| 학습 진단 | model-val MSE·latent std·masked/context raw loss·α 반영 loss·teacher/Student patch 분산 | 예측·붕괴·loss 크기 점검 |
| 비용 | 추가 trainable parameter, 추론 parameter, update 시간·peak allocated, rollout 시간 | Dense의 학습 비용과 pooling의 추론 비용 구분 |

Control 대비 같은 episode의 차이를 묶어 paired bootstrap 95% 구간을 계산한다. 51개 step을 독립 표본으로 계산하지 않는다. 단일 seed 비교이므로 seed 변동까지 검증했다고 주장하지 않는다. 세 방법에 대한 비교는 탐색적 ablation으로 보고하고 선택한 한 군의 우월성을 사후 지표 선택으로 강조하지 않는다. 여유가 있으면 공통 seed를 추가하되 초기 checkpoint가 고정인 추가 학습 seed 반복임을 기록한다.

MSE의 latent 축과 분산은 모델마다 달라질 수 있으므로 군 간 MSE 숫자만으로 우열을 정하지 않는다. 좌표 L2·진단·기준선·비용을 함께 해석한다.

## 8. 우려와 해결·선택 사항

| 우려 | 발생할 수 있는 문제 | 계획·필요한 선택 |
|---|---|---|
| 추가 학습 confound | A/B/C의 개선이 방법 대신 추가 update 효과일 수 있음 | 동일 예산 Control 필수 |
| Fusion 초기화 | 임의의 960→192 layer가 기존 latent를 크게 바꿈 | CLS identity·region zero 권장; 초기 baseline 일치 검사 |
| Pooling의 정보 손실 | 8×8 평균·192 압축이 작은 공 정보를 희석할 수 있음 | 개선 가설로 취급; A 단독 및 관측 Probe 확인 |
| Auxiliary 간섭 | patch 복원은 좋아져도 dynamics·rollout은 나빠질 수 있음 | α·β warmup, main/dense loss 별도 로그; validation에서 결정 |
| Patch 수준 붕괴 | global SIGReg가 정상이어도 patch 특징은 단조로울 수 있음 | patch 공간·batch 분산과 관측 판독 점검 |
| Target 신뢰성 | EMA target은 좌표 정답이 아닌 학습 feature임 | loss 감소를 위치·기억 개선 증거로 쓰지 않음 |
| 비용 | Student 추가 forward·Teacher forward·Patch Predictor로 시간·VRAM 증가 | 이미지 수 선택 후 배정 GPU에서 smoke·50–100 update 측정 |
| 구현 계약 | model-factory는 모델 생성만 바꿈; trainer는 MSE+SIGReg만 계산 | auxiliary loss 및 optimizer 후 EMA hook을 train.py에 선택적으로 추가해야 함 |
| 추론 경로 | Teacher·Patch Predictor를 실수로 rollout에서 호출하거나 checkpoint를 누락 | 학습 checkpoint 완전 저장, 추론 export에서는 불필요 모듈 제외; strict reload 검사 |
| 관측 vs pooled Probe | pooled 0-step 변화가 Encoder 품질을 그대로 뜻하지 않음 | 관측 전용 진단 별도 유지 |
| 평가 범위 | 가시성 휴리스틱·공유 맵·모델 dynamics 오차가 섞임 | 기존 한계를 유지해 공개, 인과적 기억 향상으로 단정하지 않음 |
| Deep Self-Supervision 제외 | 원논문의 전체 recipe가 아니며 성능 trade-off 완화가 약할 수 있음 | 적용 범위를 명시. 부진해도 중간층 loss를 승인 없이 추가하지 않음 |

### 선택 상태

| 선택 | 현재 결정 | 의미 |
|---|---|---|
| 1. 초기화·비교 목적 | 확정: Maze baseline 동일 checkpoint | Control/A/B/C를 같은 모델에서 출발 |
| 2. 학습량 | 확정: 군당 10,000 추가 update | batch 16·seed 42 유지. Dense는 update당 비용이 더 큼 |
| 3. Auxiliary 이미지 수 | 실행 기본안: window당 index 2 한 장 | Main 4장·rollout 초기 관측 3장과 별개. 네 장이면 Dense loss 평균 |
| 4. Mask | 확정: 공식 이미지 block masking | 공식 영상용 mask와 구분, 기존 grid에 적용 |
| 5. Loss 시작값 | 확정: α=.1, β 최대 .5/250 update warmup, EMA=.996 | 원문 전체 recipe가 아닌 프로젝트 계수 |

2026-11-28 사용자 전체 실행 지시 후 위 기본안으로 구현·검증을 진행한다. 최종 test로 설정을 반복 튜닝하지 않는다. 현재 코드 구현·새 학습은 수행하지 않았다.

## 9. 구현 계획과 검증 관문

### Review Focus

- patch index→2D grid 대응과 CLS 제외가 정확한가.
- EMA Teacher가 초기 전이 후 복사되고 train/validation/resume에서 정확히 유지되는가.
- DPL gradient가 Student·Patch Predictor에만 흐르고 baseline target 경로는 바뀌지 않는가.
- export·factory 재로드가 학습 auxiliary 상태와 추론 main 상태를 혼동하지 않는가.
- auxiliary RNG·추가 모듈 때문에 window 목록과 공통 초기화가 달라지지 않는가.

### Task 1: Spatial Pooling

**Files:** 새 `memorymaze_lewm/spatial.py`, 새 `tests/test_spatial.py`. 기존 모델 생성 경로와 연결하는 `memorymaze_lewm/model.py`의 최소 변경.

**Interfaces:** `pool_regions(patch_tokens, grid_shape)`는 4개 구역별 feature를 반환한다. `build_model(model_config)`는 기존 encode/predict/action_encoder 계약을 유지하고 structural config에 spatial 옵션을 저장한다.

- [ ] 16×16 token의 고유 위치 값으로 구역 평균·CLS 제외·잘못된 grid 거부 테스트를 먼저 작성하고 실패 확인.
- [ ] fusion 초기값에서 baseline eval latent와 예측 출력이 일치하는 테스트 작성.
- [ ] 구현 후 위 검사와 기존 모델·rollout 테스트 통과 확인.

### Task 2: Masked auxiliary branch

**Files:** 새 `memorymaze_lewm/dense_aux.py`, 새 `tests/test_dense_aux.py`, Task 1의 모델 클래스 연결.

**Interfaces:** `auxiliary_loss(pixels)`는 masked·context·가중 loss와 진단 tensor를 반환한다. `after_optimizer_step()`은 EMA만 갱신한다. `sync_teacher_from_student()`는 초기 가중치 전이 후 한 번 호출하며 resume에서는 호출하지 않는다.

- [ ] mask 비율·원래 위치 보존·mask token 순서·Teacher no-grad·Student/aux gradient 테스트의 실패 확인.
- [ ] controlled tensor에서 masked/context 각각의 L1과 거리 가중치를 검산하는 테스트 작성.
- [ ] 실제 Teacher EMA 수치·eval 고정·validation 미갱신·독립 RNG 테스트 작성 후 구현.

### Task 3: 학습·checkpoint·export 연결

**Files:** `memorymaze_lewm/train.py`, `model.py`, `__main__.py`, `tests/test_resume.py`, 새 export/auxiliary integration 테스트.

**Interfaces:** Dense off일 때 기존 학습 식·선택·출력을 유지한다. Dense on일 때 선택적 loss와 EMA hook을 호출하고 auxiliary 진단을 별도 저장한다. Inference export는 Teacher/Patch Predictor를 제외하는 structural config와 main state만 저장하며 strict reload를 지원한다.

- [ ] Dense off 기존 모델·checkpoint가 그대로 동작하는 회귀 테스트 작성.
- [ ] 저장 전후·중단/resume에서 Teacher·optimizer·RNG·다음 update가 복원되는 테스트 작성.
- [ ] 추론 중 Teacher/Patch Predictor 호출 없이 동일 latent/rollout을 내는 export 테스트 작성 후 구현.

### Task 4: 실험 설정과 실행 자료

**Files:** 새 `configs/spatial_control.json`, `spatial_a.json`, `spatial_b.json`, `spatial_c.json`; 새 실험 실행·검증 스크립트; 이 계획에 연결되는 사용 문서.

- [ ] 각 군의 공통 초기화·split·normalizer·batch·budget·sampler를 비교해 차이가 방법 옵션뿐인지 검사.
- [ ] 전체 기존 테스트와 신규 테스트 실행. 원본 데이터·가중치가 필요한 skip은 별도 공개.
- [ ] 검토된 설정으로만 GPU smoke Job 제출. 본 비교 Job은 smoke·자원 측정 통과 후 실행.
- [ ] 선택 모델별 Probe·관측 진단·고정 test·비용·paired 비교 결과를 새 run 폴더로 저장.

## 10. 제출·보존 원칙

코드·설정·테스트·사용 문서는 feature branch에서 변경하고 PR로 제출한다. 보호된 main 직접 push·자동 병합은 하지 않는다. 새 가중치·Probe·원본 데이터·접속 정보는 Git에 올리지 않는다. 기존 baseline 파일을 덮어쓰지 않고 초기 checkpoint SHA와 새 산출물 SHA를 기록한다.

결과가 나빠지면 손실·진단·예산과 함께 보고하고 승인 없이 방법·데이터·평가 범위를 바꾸지 않는다. 구현 성공, 학습 실행, baseline 대비 개선 여부를 각각 분리해서 보고한다.

## 11. 근거

- 사용자 설계: 「LeWM 공간 표현 개선 실험 — V-JEPA 2.1 적용」 1–9절.
- 기존 baseline: `docs/BASELINE500_RESULTS.md`, `docs/BASELINE_500_PLAN.md`, `docs/BASELINE_MODEL_USAGE.md`.
- 현재 학습·추론: `memorymaze_lewm/train.py`, `model.py`, `vendor/lewm.py`, `evaluate.py`, `diagnose.py`, `__main__.py`.
- V-JEPA 2.1 §2.3.1: https://arxiv.org/html/2603.14482v3#S2.SS3.SSS1
- 공식 구현: https://github.com/facebookresearch/vjepa2
- 공식 이미지 masking 설정: https://github.com/facebookresearch/vjepa2/blob/main/configs/train_2_1/vitl16/pretrain-256px-16f.yaml (`img_mask`)

현재 문서는 최초 검토안을 바탕으로 확정 사항을 반영한 실행 계획이다. 사용자 실행 지시 후 구현·검증과 GPU 사전 점검을 완료했고 본 실험 Job 1559를 실행 중이다. 세부 진행 및 결과는 `docs/SPATIAL_DENSE_EXPERIMENT_REPORT.md`에서 구분해 보고한다.
