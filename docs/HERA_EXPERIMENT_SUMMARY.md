# HERA-inspired Anchor Memory for MemoryMaze LeWM

## 1. 목적 및 범위

기존 LeWM의 Blind Rollout 과정에서 초기 관측에 포함된 목표물(빨간 공)의 상대 위치 정보가 장기간 유지되는지 확인하고, HERA에서 착안한 메모리 읽기 경로를 추가했을 때 기존 Baseline 대비 성능이 향상되는지 비교했다. 이 구현은 원 논문의 전체 HERA 구조를 재현한 것이 아니라 **첫 이미지 기반 Anchor Memory 한 개를 사용하는 HERA-inspired 변형**이다.

## 2. 방법론 적용

### 기존 LeWM에서 유지한 부분

- ViT Encoder가 각 영상의 CLS 표현을 추출해 프레임별 Latent로 변환한다.
- Action-conditioned 6-layer Transformer Predictor와 기존 예측 출력 경로를 유지한다.
- 관측이 차단된 평가에서는 초기 관측 3장 및 이후 기록된 Action을 사용하고, 예측 Latent를 다시 입력하는 방식으로 50 Step까지 Rollout한다. 미래 RGB·정답 좌표를 Predictor에 입력하지 않는다.

### 추가한 부분 (`hera_model/hera.py`)

1. **Anchor Memory M0:** 초기 이미지의 ViT 패치 특징 256개와 각 패치의 (행, 열) 위치를 저장한다. 초기의 CLS→Latent 경로와 분리되며, 하나의 Blind Rollout 동안 원래 패치 뱅크를 고정한다. 패치 특징 전체를 압축하지 않는다.
2. **Memory / Workspace Register:** 각 예측 시점에 두 학습 가능 Register 토큰을 추가한다. 토큰 순서는 시점마다 `[Memory, Workspace, Latent]`이며, 인과적 Attention이 미래 시점으로의 정보 누수를 막도록 구성했다.
3. **Gated Cross-Attention:** 여섯 Transformer Block 중 세 번째 Block을 지난 뒤 **Memory Register만** 고정 Anchor Memory를 조회한다. 조회 결과에 학습 가능한 Gate를 적용한 뒤 Memory Register를 갱신한다. 이후 4~6번째 Block에서 읽어온 단서를 예측 Latent에 반영할 수 있다.
4. **출력 및 상태 초기화:** 최종 예측에는 Latent 토큰의 출력만 사용한다. 독립적인 Episode/평가 구간이 바뀔 때 Anchor Memory를 초기화한다.

이 구조는 과거 관측의 시각적·공간적 단서를 긴 Blind Rollout에서도 다시 참조할 수 있는 경로를 제공한다. **경로를 구현했다는 사실과 실제로 그 경로가 성능 향상을 만들었다는 주장은 구분한다.**

## 3. 실험 조건

| 항목 | 설정 |
|---|---|
| 환경 | MemoryMaze 9×9 |
| 데이터 | 공식 NPZ 1,200 Episodes; SHA-256 불일치 0, Schema 오류 0 |
| 모델 Train / Validation | 500 / 100 Episodes |
| Probe Train / Validation / Test | 승인 구간 208 / 72 / 156 |
| 초기화 | Baseline 및 HERA 공통 구조는 동일한 공개 LeWM 가중치에서 시작; HERA 신규 모듈 별도 초기화 |
| 학습 예산 | 10,000 Optimizer Updates, Batch 16, Seed 42, Learning Rate 5e-5 |
| 모델 선택 | Model Validation Prediction MSE 최소 시점 |
| 평가 | 동일 승인 구간, 초기 관측 후 0~50 Step Blind Rollout |
| 위치 평가 | 각 모델별로 동일한 규칙으로 별도 학습한 Ridge Linear Probe; 평균 위치 L2 오차 (격자 칸) |

## 4. 실행·검증 결과

- HERA 공개 초기화 Audit: `PASS` (공통 가중치 Tensor 297개 검증, HERA 신규 Tensor 12개).
- 실제 데이터에서 1→2 Update 학습 및 Checkpoint 재개 테스트 완료.
- HERA 정식 학습: **10,000 / 10,000 Updates 완료**, 최적 Validation Prediction MSE **0.0275618097**, 선택 모델 **Update 8,000**.
- 50-step Rollout: 승인 평가 구간 **436/436 성공**.
- Position Probe: 선택 Ridge `λ=0.001`; Test Step 50 HERA 평균 L2 오차 **4.3102882542**.

| 지표 (낮을수록 좋음) | Baseline | HERA | 해석 |
|---|---:|---:|---|
| Step 50 평균 위치 L2 오차 | 4.282160 | 4.310288 | HERA 약 0.66% 악화 |
| Step 1~50 평균 위치 L2 오차 | 2.781314 | 2.889943 | HERA 약 3.91% 악화 |

Step별 비교 곡선에서는 초반에는 큰 차이가 없으나, 대략 Step 20 이후 중·후반 구간에서 HERA의 오차가 더 크게 나타나는 경향이 있다. 최종 Step 50에서는 두 모델의 차이가 다시 작아진다.

**결론:** 해당 단일 실험 조건에서 제안한 HERA-inspired 구조의 장기 공간 위치 정보 유지 성능 개선은 관찰되지 않았다.

## 5. 해석의 범위와 제한

- 기존 Trainer는 4-frame Window에서 짧은 미래 Latent를 예측하는 방식이다. 따라서 50-step 장기 메모리 활용을 충분히 학습했는지는 별도로 검증되지 않았다.
- Probe 오차는 Latent에 포함된 정보의 양뿐 아니라 읽기 모델(Probe)의 적합 능력에도 영향을 받는다. 성능 악화의 원인을 메모리 구조 하나로 단정하지 않는다.
- 이번 비교는 단일 Seed/실행이다. 통계적 유의성 검정이나 다중 Seed 재현성을 주장하지 않는다.
- Episode 분할은 분리되어 있지만 동일 Maze Layout이 다른 분할에 존재할 수 있다. 완전히 새로운 Layout에 대한 일반화 결과로 확대 해석하지 않는다.
- 비교는 10,000 Optimizer Update를 맞춘 것이며, HERA의 추가 파라미터·연산으로 총 계산량이 같다는 뜻은 아니다.
- 본 단계의 목표는 팀원별 대안 방법론의 **최초 적용 및 Baseline 비교**다. 메모리 읽기 활성도 측정, Ablation, 장기 시퀀스 재학습 등은 향후 선택적 분석 과제이다.

## 6. 저장소 파일 구성

이 저장소의 HERA 관련 파일은 아래와 같이 구성한다. **아래에 적힌 상대 경로는 이 브랜치에 포함되는 파일을 뜻하며**, `runs/` 등 개인 실행 디렉터리는 포함하지 않는다.

| 위치 | 역할 |
|---|---|
| `hera_model/hera.py`, `hera_model/__init__.py` | HERA-inspired 모델·Anchor Memory·Register와 모델 Factory |
| `hera_model/train_controlled.py`, `hera_model/verify_pretrained.py` | 공개 LeWM 초기화 감사 및 통제된 모델 학습 |
| `hera_model/evaluate_controlled.py` | 승인구간 검증, Rollout, Probe, Baseline 비교 |
| `hera_model/verify_pipeline.py` | 통합 동작 확인 도구 |
| `hera_model/test_hera_model.py`, `test_hera_pipeline.py`, `test_pretrained.py`, `test_evaluation.py` | 모델·초기화·평가 동작 테스트 |
| `docs/HERA_TRAINING.md` | 동일 출발점 및 학습 재현 명령 안내 |
| `docs/HERA_EVALUATION.md` | 평가·비교 재현 명령 안내 |
| `docs/results/hera_training_summary.json` | 이번 10,000 Update 학습 완료 기록 |
| `docs/results/hera_comparison.json` | 실제 Baseline–HERA 비교 수치 |
| `docs/figures/hera_comparison.png` | Step별 위치 L2 오차 비교 그래프 |

정식 실행 시 생성되는 원본 데이터(`data/`), 모델 Checkpoint·Optimizer 상태·중간 Latent(`runs/`), 기존 Baseline 배포물(`artifacts/`), 가상환경, 개인 로그 및 인증정보는 **Git 소스 저장소에 포함하지 않는다.** 해당 자료는 기존 공식 데이터 확보 안내 및 배포 Baseline 경로를 따라 별도로 준비한다. 새로운 HERA Checkpoint 배포가 필요하다면 추후 용량과 사용 권한을 확인하고 GitHub Release 등의 별도 경로를 사용한다.

**회의 중 참고하기 위한 발표·토론용 요약은 이 GitHub 문서와 별개의 자료로 작성한다.**
