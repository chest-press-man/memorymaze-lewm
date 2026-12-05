# V-JEPA 2.1 기반 LeWM의 LSTM 메모리 확장 실험

## 1. 실험 목적

Memory Maze 환경에서 초기 RGB 관측 3장만 제공한 뒤 이후 50스텝의 관측을 차단했을 때, LSTM 메모리 모듈을 결합한 LeWM의 예측 latent(`pred`)에서 초기에 빨간 공을 보았는지(`seen`) 여부를 더 정확하게 판별할 수 있는지 평가합니다. 비교 기준(Baseline)은 **V-JEPA 2.1 아이디어를 적용한 LeWM B (seed 42)** 모델입니다.

---

## 2. 실행 환경과 입력 파일

* **실행 환경:** Python / PyTorch 기반 학습 및 평가 환경 (기존 학부 서버 Conda 환경 재사용, 상세 패키지 목록 및 체크섬은 저장소 내 환경 설정 파일 및 `status/preflight.json` 참조)
* **기준 코드 및 Probe:** 팀 저장소 [memorymaze-lewm의 `efd8414`](https://github.com/chest-press-man/memorymaze-lewm/tree/efd8414) 커밋 `efd8414`의 공식 **seen-probe** 및 상대 좌표 Probe 평가 코드 사용
* **데이터 분할 및 Manifest:**
* 공통 데이터 분할: `PS/_common/data/splits.json`
* Seen 평가용 데이터셋: 팀 규약(`--strict` 후보 추출 및 `review --auto`)으로 자체 생성한 `PS/_common/artifacts/vjepa21_seen_v2/seen_manifest_auto.json` (상대 좌표 평가 시 승인 구간 파일 `PS/_common/data/segments_reviewed.json` 사용)


* **Baseline 체크포인트:** 팀 릴리스(`team-models-20261201`)의 **B seed 42** (`inference.pt`, 해시 접두사 `b888d3213e8b4bb4` / 원본 `f74efbefa5c142ee`)

---

## 3. 재실행 방법

작업 디렉터리 `~/workspace/lewm-project/PS/LeWM-S3-S4` 기준으로 아래 순서대로 실행합니다.

### 1) 체크포인트 및 Manifest 준비

```bash
cd ~/workspace/lewm-project/PS/LeWM-S3-S4
bash prepare_hufs.sh release
bash prepare_hufs.sh manifest

```

* 준비가 완료되면 `PS/_common/artifacts/vjepa21_seen_v2/seen_manifest_auto.json`이 생성됩니다.

### 2) 단계별 학습 및 평가 실행 (`0 → 1 → 2 → 3all`)

```bash
run_name=002_repro

# 0단계: 사전 점검 및 Baseline(B seed 42) 기준 성능 측정
bash submit_hufs.sh "$run_name" 0

# 1단계: LSTM 메모리 모듈 초기 학습 및 검증
bash submit_hufs.sh "$run_name" 1

# 2단계: 1단계 완료 후 results/gates.json의 gate1.pass가 true일 때만 실행
bash submit_hufs.sh "$run_name" 2

# 3단계: 3a, 3b, 3c, 3d 실험군을 순차 일괄 실행 (단일 Job, 기본 12시간)
bash submit_hufs.sh "$run_name" 3all

```

* 각 Job의 진행 상태는 `runs/<RUN_NAME>/jobs.tsv` 마지막 줄의 Job ID로 확인하며, 시간 초과로 중단된 경우 동일 명령을 재제출하면 완료된 단계와 체크포인트를 자동으로 이어받습니다.

### 3) 상대 좌표 Probe 추가 평가 (선택)

```bash
bash submit_hufs.sh "$run_name" position

```

* 결과는 `runs/002_repro/position/001_ridge/comparison.csv`에 저장됩니다.

---

## 4. 주요 결과

자체 자동 검수 manifest(`seen_manifest_auto.json`) 및 공통 승인 구간 기준, Baseline(B seed 42) 대비 최종 2단계 모델(`s2_lstm_inj_ms_rev`)의 핵심 지표 변화는 다음과 같습니다.

| 평가 항목 | 지표 정의 | Baseline (B seed 42) | 개선 모델 (`s2_lstm_inj_ms_rev`) | 비고 |
| --- | --- | --- | --- | --- |
| **Seen 판별 성능** | Test 장기 `pred` AUROC (h20·30·40·50 평균) | `0.522` | **`0.654`** | **+0.132 향상** |
| **상대 위치 추정** | h50 빨간 공 상대 위치 L2 오차 (격자 칸) | `4.109` | `4.208` | +0.100칸 (오차 소폭 증가) |

* **0~3d 전체 단계 상세 결과:**
* [0~3d 전체 seen-probe 결과](results/001_seen_auto/summary.csv)
* [상대 좌표 Probe 비교 결과](results/001_seen_auto/position-comparison.csv)
* [LSTM 연구 결과 보고서](<reports/LSTM 연구 결과 보고서.pdf>)

---

## 5. 체크포인트와 Probe 사용법

* **최우수 모델 체크포인트:** `s2_lstm_inj_ms_rev.pt` (LSTM 기억 주입 + 다단계 예측 + 초기 latent 복원 적용 모델)
* **모델 로딩 진입점:** `lewm_memory.adapter:build_adapter`
* **배포 상태:** 현재 학부 GPU 서버 내부 실험 디렉터리(`runs/<RUN_NAME>/`)에 체크포인트와 짝 Probe 가중치가 보관되어 있으며, 외부 공유용 릴리스 링크는 추후 업로드 후 이 섹션에 추가할 예정입니다.