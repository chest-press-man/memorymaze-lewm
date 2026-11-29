# HERA — 50-step Rollout 및 Position Probe 평가 재현

평가 목적과 해석은 [`HERA_EXPERIMENT_SUMMARY.md`](HERA_EXPERIMENT_SUMMARY.md)를 참고한다. 이 문서는 **실행 순서와 기대 산출물**만 다룬다.

## 1. 평가 조건 검증 (CPU)

기존 Baseline 배포물의 `artifacts/baseline500_v2/protocol_manifest.json` 및 `metrics.json`과 데이터의 승인 구간을 대조한다.

```bash
jobsubmit -c 2 -m 4G -G 0 -t 0-00:10:00 \
  conda run -n hera-lewm python -m hera_model.evaluate_controlled preflight
```

성공 조건: `status: PASS`, `approved_segments: 436`, `segment_semantic_match: true`.

## 2. 선택 Checkpoint에서 50-step Blind Rollout (GPU)

학습이 `updates:10000`, `completed:true`로 정상 종료됐음을 확인한 후 실행한다. 모델은 Validation 기준 `best.pt`를 선택한다.

```bash
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-02:00:00 \
  conda run -n hera-lewm python -m hera_model.evaluate_controlled rollout \
  --training-run runs/hera_public_10000 \
  --out runs/hera_public_10000_eval/latents
```

성공 조건: `status: PASS`, `attempted: 436`, `successful: 436`. 초기 시점 0은 관측 Latent이며, 1~50은 미래 예측 Latent다. 모델에는 미래 RGB와 위치 정답을 입력하지 않는다.

## 3. 모델별 Ridge Position Probe (CPU)

```bash
jobsubmit -c 3 -m 16G -G 0 -t 0-01:00:00 \
  conda run -n hera-lewm python -m hera_model.evaluate_controlled probe \
  --latents runs/hera_public_10000_eval/latents \
  --out runs/hera_public_10000_eval/probe
```

Probe Train 208, Val 72, Test 156의 동일 승인 구간을 유지한다. Baseline과 HERA의 Probe는 **가중치를 공유하지 않고**, 동일 규칙에 따라 별도로 학습한다. 산출물은 `metrics.json`, `metrics.csv`, `predictions.npz`, `position_error.png`, `probe.npz`다.

## 4. Baseline 비교 (CPU)

```bash
jobsubmit -c 2 -m 4G -G 0 -t 0-00:20:00 \
  conda run -n hera-lewm python -m hera_model.evaluate_controlled compare \
  --hera-metrics runs/hera_public_10000_eval/probe/metrics.json \
  --out runs/hera_public_10000_eval/comparison
```

**필수 인자는 `--hera-metrics`이며 `--probe`가 아니다.** `comparison.json`, `comparison.csv`, `comparison.png`를 생성한다. 비교가 완료되면 GitHub에는 실제 실행에서 생성된 JSON과 PNG만 선택적으로 복사한다. 원본 평가 산출물을 Git에 모두 올리지는 않는다.

성공 조건: `status: PASS`. 이번 실험에서 Step 50 Baseline 4.2821596, HERA 4.3102883; 1~50 평균 Baseline 2.7813138, HERA 2.8899428로 성능 향상은 관찰되지 않았다.

## 해석과 재현성 주의

- 배포 Baseline은 Step별 집계값이므로 동일 Test 구간에 대한 Episode별 paired significance test를 수행했다고 주장하지 않는다.
- 4-frame Window 학습은 50-step 메모리 사용의 충분한 학습을 보장하지 않는다.
- 비교는 학습 Update 및 평가 조건을 통제한 것이며, 추가 메모리 모듈의 파라미터/연산 증가 효과와 분리되지 않는다.
- 현재 경로에는 이미 성공적으로 수행한 결과가 있으므로 재실행이 필요 없다. 새 실행에는 새 `--out` 경로를 사용한다.

## 선택적 테스트

```bash
jobsubmit -c 2 -m 8G -G 0 -t 0-00:10:00 \
  conda run -n hera-lewm python -m pytest -q hera_model/test_evaluation.py
```
