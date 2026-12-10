# LeWM / MemoryMaze: Position Auxiliary Loss (Seed 42)

이 저장소는 LeWM 기반 MemoryMaze **위치 보조 손실(Position Auxiliary Loss)** 실험 ③·④의 **코드와 평가 근거**를 공유하기 위한 독립 브랜치다. 기존 V-JEPA 개선 브랜치에 병합하기 위한 PR이 아니며, 장기 공간 기억 성능 향상을 입증했다고 주장하지 않는다.

## 1. 범위와 코드 계보

공통 프로젝트는 [memorymaze-lewm](https://github.com/chest-press-man/memorymaze-lewm)이다. 기존 실험에서는 일반 LeWM(Control)을 기준으로 V-JEPA에서 참고한 공간 보조 학습 변형을 비교했으며, 그중 **Dense B**는 patch-level 보조 학습을 추가한 모델이다. 관련 선행 구현 및 실험 배경은 [`docs/SPATIAL_DENSE_EXPERIMENT_REPORT.md`](docs/SPATIAL_DENSE_EXPERIMENT_REPORT.md), seed 42의 기존 집계 자료는 [`docs/vjepa-seed42-paired-comparison.json`](docs/vjepa-seed42-paired-comparison.json)에 있다.

이번 공유본에는 Control에 위치 손실만 추가한 ③과 Dense B에 동일한 위치 손실을 추가한 ④를 함께 포함한다. 두 모델 모두 **동일한 `baseline500-v2` 사전학습 체크포인트에서 별도로 시작**했다. 이미 10,000 updates를 학습한 ①·② 체크포인트를 이어 학습한 것이 아니다.

Position Loss 구현은 프로젝트 진행 중 ChatGPT의 도움으로 생성·통합된 코드이며, **어떤 특정 논문의 공식 구현 또는 직접 재현으로 확인된 것은 아니다.** 선행 코드의 계보와 이 독립 브랜치의 Git 커밋 계보는 다를 수 있다. 병합 과정의 파일 단위 검증 요약은 [`docs/INTEGRATION_AUDIT.json`](docs/INTEGRATION_AUDIT.json)에 기록한다.

| 실험 | 모델 | 추가 학습 목표 | 이 브랜치의 자료 |
|---|---|---|---|
| ① Control | 기본 LeWM | 없음 | 팀원이 제공한 seed 42 집계 결과 |
| ② Dense B | 기본 LeWM + Dense B | Dense patch 보조 손실 | 팀원이 제공한 seed 42 집계 결과 |
| ③ Control + Position | 기본 LeWM + 위치 헤드 | 위치 보조 손실 | 코드 및 완료된 학습·평가 기록 |
| ④ Dense B + Position | Dense B + 위치 헤드 | Dense patch + 위치 보조 손실 | 코드 및 완료된 학습·평가 기록 |

## 2. 위치 보조 학습 설계

학습 과정에서 **예측된 192차원 latent**에 선형 위치 헤드(`Linear(192, 2)`)를 연결한다. 4개 이미지로 이루어진 학습 창에서 생성되는 **3개의 shifted latent**에 대해 빨간 공의 에이전트 기준 상대 좌표 정답을 사용한다.

```text
position_loss = 0.01 * SmoothL1(position_head(predicted_latent), relative_position / 10.0)
```

③은 [`memorymaze_lewm/control_position.py`](memorymaze_lewm/control_position.py), ④는 [`memorymaze_lewm/position_aux.py`](memorymaze_lewm/position_aux.py)에 구현되어 있다. ④에서는 기존 Dense B 손실도 유지한다. 위치 헤드는 **학습 전용**으로, 추론 체크포인트에서는 제거한다. 위치 정답은 학습에 감독 신호로 쓰이며, 50-step open-loop 평가의 Predictor 입력으로 전달되지 않는다. 따라서 ③·④를 순수 자기지도 학습 실험이라고 부르지 않는다.

손실 계수 `0.01`, 좌표 스케일 `/10`, Smooth L1의 선택은 이 실험의 설정이지 별도 하이퍼파라미터 탐색으로 최적화되거나 특정 논문에서 유도된 값이 아니다. 또 3-step teacher-forced 보조 감독과 50-step open-loop 평가는 서로 다른 조건이다.

**공통 실험 조건(③·④):** seed 42, 10,000 parameter updates, batch size 16, history 3, 이미지 크기 224, AdamW learning rate `5e-5`, weight decay `1e-3`, SIGReg weight `0.09`. 학습 설정은 [`configs/position_control.json`](configs/position_control.json), [`configs/position_b.json`](configs/position_b.json)에서 확인할 수 있다. 두 실험의 초기 체크포인트 SHA-256은 다음과 같다.

```text
55ccdf3d4d4530a3eca1eea4df2a98bd001e3824c0cc37d5154a0a735b0ef907
```

## 3. 평가 방법과 주요 결과

사전에 승인된 평가 episode는 Probe train 208, validation 72, test 156개다. 테스트에서는 **빨간 공의 상대 위치를 예측 latent에서 읽어낸 평균 L2 오차(grid cells)**를 사용하며, **낮을수록 좋다.** Open-loop horizon은 0–50이다. **Step 0은 관측된 초기 latent이고 미래 예측값이 아니다.**

①·② 수치는 **팀원의 기존 seed 42 집계 JSON**에서 가져왔으며, ③·④는 완료된 결과의 원본 predictions/metrics를 대조해 재계산했다. 따라서 4개 모델의 표는 *기술적(descriptive) 비교*다.

| 실험군 | 평균 1–50 | 평균 20–50 | Step 50 |
|---|---:|---:|---:|
| ① Control | 2.7395 | 3.1385 | 4.1631 |
| ② Dense B | 2.7152 | 3.1067 | 4.1087 |
| ③ Control + Position | 2.7401 | 3.1386 | 4.1580 |
| ④ Dense B + Position | 2.7160 | 3.1070 | 4.1122 |

![③·④ step별 L2 오차](figures/position_error_curve_03_04.png)

*그림 1. ③과 ④의 0–50 step 평균 위치 오차. 두 곡선 모두 장기 horizon에서 오차가 증가한다. 그림의 0-step은 미래 예측이 아닌 초기 관측이다.*

![①~④ 집계 성능 비교](figures/four_methods_comparison.png)

*그림 2. ①~④의 공통 세 지표. ①·②는 팀원 원본 집계 자료, ③·④는 이번 실험의 원본 평가 자료에 기반한다.*

### 대응 bootstrap 비교의 정확한 의미

같은 **156개 episode**를 사용한 ③·④에 대해서만 episode 단위로 대응 bootstrap을 재계산했다(20,000회, seed 42, percentile 95% CI). **④ − ③**의 음수 값은 Dense B + Position이 더 작은 오차를 보인다는 뜻이다.

| 평가 범위 | ④−③ 평균 차이 | 95% bootstrap CI |
|---|---:|---|
| Step 1–50 | −0.0241 | [−0.0521, 0.0044] |
| Step 20–50 | −0.0317 | [−0.0719, 0.0087] |
| Step 50 | −0.0458 | [−0.1339, 0.0409] |

**중요:** 이 대응 비교는 **Position Loss가 존재하는 상태에서 Dense B가 추가된 차이(③ vs ④)**를 측정한다. **Position Loss 자체의 효과(① vs ③, ② vs ④)에 대한 신뢰구간이 아니다.** 해당 비교에는 여기 포함되지 않은 ①·②의 동일 episode 단위 원본 예측 파일이 필요하다. ①→③과 ②→④의 집계 평균 차이는 매우 작지만 통계적으로 유의미한 개선 또는 무효과를 확정할 수 없다. ③·④ 차이의 신뢰구간은 모두 0을 포함한다.

별도로 실제 **관측 latent**를 사용하는 Ridge Probe 진단의 테스트 평균 L2는 ③ `0.8371`, ④ `0.8252`다. 이는 rollout Probe와 **별도로 학습·선택된 Probe**이므로 그 값을 50-step 오차에서 빼서 기억 손실량으로 간주하지 않는다. Visibility 분류에 휴리스틱이 포함될 수 있으며, 위치 오차만으로 특정 객체의 인과적 장기 기억이 증명되지는 않는다.

## 4. 결과 근거와 재생성

| 경로 | 내용 |
|---|---|
| [`results/comparison/four_methods_summary.csv`](results/comparison/four_methods_summary.csv) | ①~④ 세 지표 및 서로 다른 출처 표시 |
| [`results/comparison/position_horizon_curves.csv`](results/comparison/position_horizon_curves.csv) | ③·④의 0–50 step 평균 오차 51개 지점 |
| [`results/comparison/position_paired_bootstrap.json`](results/comparison/position_paired_bootstrap.json) | ③·④ episode 대응 분석·신뢰구간 |
| [`results/comparison/observed_diagnostic_summary.json`](results/comparison/observed_diagnostic_summary.json) | 관측 latent 진단(별도 Probe) |
| [`results/source/`](results/source/) | 원본 결과에서 재생성한 검토용 JSON(내부 절대경로 제거) |
| [`results/SOURCE_MANIFEST.json`](results/SOURCE_MANIFEST.json) | 입력 파일의 SHA-256 및 생성 파일 해시 |
| [`scripts/generate_position_results.py`](scripts/generate_position_results.py) | 기존 완료된 실험의 NPZ·JSON 검증 후 결과 재생성 |

데이터 생성 스크립트는 기존 완료된 실험의 `probe/predictions.npz`, `probe/metrics.json`, `latents/provenance.json`, `train/training_summary.json`, `observed_diagnostic/metrics.json`을 읽는다. ③·④에서 episode, horizon, target, 분할 해시가 일치하는지와 저장된 error/metric이 맞는지를 검사한다. **원본 실험 폴더나 모델 체크포인트는 변경하지 않는다.** 공유 JSON에서 서버 내부 절대경로는 제거하고 원본의 해시만 남긴다.

```bash
cd ~/workspace/position-share-integration-v1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 conda run --no-capture-output -n hera-lewm \
  python scripts/generate_position_results.py
```

스크립트는 기본적으로 저장소와 같은 상위 폴더의 `position-results/control-full-001`(③), `position-results/full-001`(④)을 읽는다. 원본 위치가 다른 경우 `POSITION_RESULTS_ROOT=/path/to/position-results` 환경변수를 설정한다. 이 과정은 **이미 완료된 실험의 후처리**이며 학습을 다시 실행하지 않는다.

## 5. 소스 코드·실행 진입점·검증

| 경로 | 역할 |
|---|---|
| [`scripts/control_position_run.py`](scripts/control_position_run.py) | ③의 preflight, smoke, full 실행 |
| [`scripts/position_run.py`](scripts/position_run.py) | ④의 preflight, smoke, full 실행 |
| [`memorymaze_lewm/spatial_dense.py`](memorymaze_lewm/spatial_dense.py) | Dense B 관련 학습 모듈 |
| [`memorymaze_lewm/model.py`](memorymaze_lewm/model.py) | 모델 생성·추론 adapter |
| [`memorymaze_lewm/__main__.py`](memorymaze_lewm/__main__.py) | 명령행 export(③·④ factory 지원) |
| [`tests/`](tests/) | 통합본 회귀 테스트 |
| [`memorymaze_lewm/vendor/SOURCES.json`](memorymaze_lewm/vendor/SOURCES.json) | 포함된 외부 코드 출처·라이선스 |

두 실험 모두 `--mode {check,smoke,full}`, `--checkpoint`, `--splits`, `--segments`, `--out`을 받는다. 아래는 **학습을 실행하지 않는 preflight 형식의 예시**다. 원본 checkpoint·split·segment 경로를 기존 클러스터 실제 파일로 지정해야 하며 `--out`은 존재하지 않는 새 경로여야 한다.

```bash
python -m scripts.control_position_run --mode check \
  --checkpoint /path/to/baseline500_v2/inference.pt \
  --splits /path/to/splits.json \
  --segments /path/to/segments_reviewed.json \
  --out /path/to/new-output-directory
```

④는 `scripts.control_position_run` 대신 `scripts.position_run`을 사용한다. 실제 smoke/full 학습은 GPU 할당 Job 안에서만 실행해야 한다. **이 공유본에는 원본 NPZ 데이터와 대용량 `.pt` 체크포인트를 포함하지 않는다.** 재학습이나 추론을 그대로 수행하려면 별도로 제공된 정당한 데이터 접근 권한과 모델 파일이 필요하다.

클러스터의 `hera-lewm` 환경에서 확인한 기존 전체 회귀 테스트 결과는 **62 passed, 1 skipped, 1 warning**이다. Skip은 실제 학습 데이터/원본 가중치가 필요한 통합 테스트이며, warning은 원본 체크포인트가 없는 테스트 환경의 모델 보관 기능 경고다. 이 결과는 실행 테스트 통과를 뜻하지만 학습 재실행이나 별도 random seed에서의 재현을 뜻하지 않는다.

추론 아티팩트 SHA-256(실제 가중치 파일은 별도 보관):

- ③ Control + Position: `4f1fc777e950cd30429fb25ea5fb9c445fdb9b9444d502ecdde3c623be7e40f2`
- ④ Dense B + Position: `59559540b12dc949322169ca6701284fb86dc6567f9aa83bfb8941a0a42a2399`

## 6. 해석상의 제한

본 결과는 **seed 42 단일 설정**과 사전 정의된 156개 테스트 episode에 한정된다. Position Loss 설정의 탐색, 다중 seed 확인, 가림 조건의 인과적 통제 실험, 기존 ①·② episode별 결과를 이용한 Position Loss 효과의 대응 검정은 수행되지 않았다. 학습 중 보조 감독은 짧은 shifted prediction에 적용되며, 최종 체크포인트는 장기 위치 성능을 직접 최적화하여 선택하지 않았다. 따라서 **명확한 장기 공간 기억 개선을 관찰하지 못했다**는 범위에서만 결론을 내린다.
