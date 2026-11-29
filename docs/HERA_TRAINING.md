# HERA — 초기화 및 학습 재현

이 문서는 `docs/HERA_EXPERIMENT_SUMMARY.md`에서 설명한 구현을 **동일 조건으로 실행하는 방법**을 기록한다. 방법론 설명과 결과 해석은 실험 요약 문서를 참고한다.

## 전제 조건

- 저장소의 Python 3.11 환경과 `requirements-linux.txt` 의존성을 설치한다.
- 학교 클러스터에서 계산을 수행할 때는 로그인 노드가 아니라 `jobsubmit`을 사용한다.
- 기존 Baseline과 동일한 데이터·분할·검수 파일을 준비한다. 원본 NPZ, Baseline 배포 파일, 학습 결과는 Git에 포함되지 않는다.
- 이 실험에서 공개 LeWM Cube 가중치로 공통 파라미터를 초기화한다. 학습 완료 Baseline Checkpoint로 HERA를 warm-start하지 않는다.

## 데이터 확보·검수

클러스터 작업 루트에서 (원본 데이터 다운로드는 파일 전송 작업):

```bash
python -m memorymaze_lewm acquire --root data --train 1000 --eval 200 --eval-skip 40 --workers 2
jobsubmit -c 3 -m 20G -G 0 -t 0-01:00:00 \
  conda run -n hera-lewm python scripts/prepare_cloud.py 500
jobsubmit -c 2 -m 8G -G 0 -t 0-00:30:00 \
  conda run -n hera-lewm python scripts/apply_review_cloud.py
```

원본 1,200 Episode, SHA 오류 0, 모델 분할 500/100, 승인 평가 구간 208/72/156을 확인한다. 기존 Baseline과 동일한 검수 기준을 유지한다.

## 공개 가중치 및 초기화 검증

```bash
python -m memorymaze_lewm pretrained --out data/pretrained/cube
jobsubmit -c 3 -m 20G -G 0 -t 0-00:30:00 \
  conda run -n hera-lewm python -m hera_model.verify_pretrained \
  --pretrained data/pretrained/cube \
  --out runs/hera_public_init_audit.json
```

`status: PASS` 및 `initialization: PUBLIC_LeWM_only`을 확인한다. 공개 원본의 Action Encoder 차원과 MemoryMaze 6-Action 입력이 달라 Action Encoder는 공통 기준에 따라 재초기화하고, HERA 전용 Register 및 메모리 모듈은 새로 초기화한다.

## 정식 학습

```bash
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-08:00:00 \
  conda run -n hera-lewm python -m hera_model.train_controlled \
  --config configs/baseline500.json \
  --splits data/splits.json \
  --pretrained data/pretrained/cube \
  --run runs/hera_public_10000
```

`runs/hera_public_10000/training_summary.json`에서 `updates: 10000`, `completed: true`를 확인한다. **이미 완료한 실행 디렉터리에 같은 명령을 다시 제출하지 않는다.** 새 재현 실행은 별도 `--run` 경로를 쓴다. 중단된 실행의 Checkpoint 재개는 `--resume`을 사용하며 이때 `--pretrained`를 동시에 지정하지 않는다.

본 실험의 선택 Checkpoint는 Validation Prediction MSE 최소 시점인 Update 8,000이며, 완료 기록은 [`results/hera_training_summary.json`](results/hera_training_summary.json)에 있다. 학습 완료 여부와 장기 공간 기억 성능 향상 여부는 별개이다.

## 선택적 테스트

클러스터에서는 테스트도 CPU Job으로 실행한다.

```bash
jobsubmit -c 2 -m 8G -G 0 -t 0-00:10:00 \
  conda run -n hera-lewm python -m pytest -q hera_model/test_pretrained.py
```

> 참고: 이 문서의 명령은 현재 프로젝트 경로에서 실행하는 예시다. 실행 제한 시간은 Job 대기 시간을 포함하지 않는 최대 허용 시간이며 실제 소요 시간의 보장은 아니다.
