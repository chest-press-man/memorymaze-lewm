# 성원 모델 관리 적용 현황

## 모델 ID와 완료 상태

| 항목 | 관리 방식 | 상태 |
|---|---|---|
| LeWM + Dense | model_id=spatial_dense_fixed_budget_b | seed42/43/44 가중치 보존 완료 |
| 기존 위치 Probe | 각 가중치의 evaluations 하위 별도 버전 | 완료된 산출물 보존 |
| 새 관측 경험 Probe | feat/red-ball-seen-probe, 별도 평가 종류 | 개발 중·결과 미등록 |

모델 카드: [models/lewm-dense.json](../models/lewm-dense.json). 카드에는 완료된 가중치의 hash와 새 Probe의 미완료 상태만 적는다. 실제 파일 목록은 model-store의 manifest다. 카드가 가중치를 대체하거나 새 Probe를 실행하는 것은 아니다.

기존 config의 purpose를 자동 model_id로 사용하는 규칙을 유지하므로 지난 실험 config·checkpoint를 고치거나 모델 ID를 바꿔 중복 복사하지 않는다. 다음 실행도 같은 모델 ID 아래 새 checkpoint hash로 보존된다. 기존 Control/A/C도 각자의 purpose 이름 아래 보존돼 있다.

## 이번 코드 반영

모델 관리 기능을 V-JEPA 작업 브랜치에 통합한다. Dense Teacher/Patch Predictor 제외 export와 source_code/서명 보존·자동 모델 등록을 함께 유지한다. 학습식·데이터·기존 설정·가중치를 바꾸지 않는다. 공통 코드와 V-JEPA 코드가 함께 동작하는 export/strict reload/보존 테스트를 추가한다.

앞으로 이 브랜치의 기존 spatial_run 명령을 사용하면 export와 위치 Probe 완료 시 등록된다. 과거 실험 source.zip은 코드 출처가 checkpoint에 기록되지 않아 미확인 상태이며, 이번 코드 병합으로 과거 코드 출처를 소급 확정하지 않는다.

## 새 경험 Probe 처리

관측 경험 Probe는 기존 위치 Probe와 다르다. 현재 개발 중인 별도 작업 공간·파일·학습·평가를 수정하거나 실행하지 않는다. 모델의 완료 상태가 새 Probe까지 완료됐다는 뜻이 아니다.

완료 후 작업자가 다음을 충족하면 같은 모델의 새 evaluations 버전으로 추가한다.

- 어떤 world-model checkpoint를 썼는지 provenance.checkpoint_hash 기록.
- 실제 Probe 파일의 probe_sha256 기록.
- 경험 label 정의와 학습·validation/test manifest hash 기록.
- 평가 종류를 seen_red_experience로 명시.
- 아래 archive_model을 호출하거나 model-archive CLI 사용. probe/metrics는 둘 다 완료된 파일을 지정.

```python
from memorymaze_lewm.registry import archive_model
archive_model(
    checkpoint='path/to/inference.pt',
    probe='path/to/completed_seen_probe.pt',
    metrics='path/to/completed_seen_metrics.json',
)
```

Probe 파일은 위치 head의 probe.npz가 아닌 별도 파일이어도 된다. 메타데이터의 checkpoint/Probe hash는 반드시 실제 파일과 일치해야 한다. 기존 위치 평가 폴더에 새 경험 결과를 덮어쓰지 않는다. 새 Probe 작업자는 공통 관리 코드 반영 시 직접 충돌을 확인해야 하며, 현재 진행 중인 작업 공간에 자동 merge하지 않는다.

## GitHub 상태

모델 관리 PR #3과 V-JEPA PR #2의 feature branch에서 반영한다. main 자동 병합 없음. 새 경험 Probe의 미완성 파일은 이 PR에 포함하지 않는다. 원본 run·가중치·평가 파일 변경 없음.
