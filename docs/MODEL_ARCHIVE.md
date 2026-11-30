# 모델 자동 보존 및 팀 브랜치 관리

## 동작

모델별 코드를 기존 factory/adapter 방식으로 유지하고, 결과 파일은 자동 보존한다. 이 기능은 팀원 코드를 자동 병합하지 않는다.

- train은 checkpoint에 코드 commit/branch/dirty를 기록한다. 다른 코드로 resume하면 이력을 남기고 단일 clean commit이라고 주장하지 않는다.
- export는 추론 가중치·model config·train config를 자동 보존한다.
- probe 평가가 끝나면 정확히 그 모델의 Probe·metrics를 연결해 자동 보존한다. checkpoint hash와 새 metrics의 probe hash가 모두 일치해야 한다.
- 같은 파일은 중복 보존하지 않는다. 가중치가 달라지면 새 모델 버전, Probe/결과가 달라지면 새 평가 버전을 만든다. 기존 파일은 덮어쓰지 않는다.
- clean commit이 기록돼 있고 Git에서 해당 commit을 찾을 수 있으면 source.zip도 자동 포함한다. dirty/legacy/복사 배포본은 출처 미확인 또는 이력을 그대로 표시하며 다른 현재 commit으로 추측하지 않는다.
- 기존 자료는 model-scan으로 등록한다. 가중치가 없거나 손상된 항목은 건너뛴 이유를 출력한다. 예전 metrics에 probe hash가 없으면 연결 검증 상태는 legacy-unverified다. 파일 복사 자체의 hash는 검사한다.

## 보존 구조

```text
model-store/
  model_id/
    checkpoint_SHA256/
      inference.pt
      model_config.json
      train_config.json
      source.zip                 # 확인 가능한 clean source만
      manifest.json
      evaluations/
        evaluation_SHA256/
          probe.npz              # 직접 등록 시 다른 확장자도 가능
          metrics.json
          manifest.json
```

Probe만 바뀌어도 원본 Probe를 덮어쓰지 않는다. capsule에는 모델 설정이 있어 서로 다른 구조를 구분하고, 목록에는 architecture hash도 포함한다. 이름이 같아도 다른 가중치는 별도 디렉터리다.

학습 config에 고유한 model_id를 권장한다. 예: `lewm`, `lewm-dense`, `r-lewm`, `sd-jepa`, `juno`, `slot-jepa`. 없으면 기존 purpose를 기본 ID로, purpose도 없으면 model factory 이름을 사용한다. 기존 고정 실험 config를 소급 변경하지 않아도 된다.

## 보관 위치

학교의 새 cluster_run.sh는 기본으로 `$HOME/workspace/model-store`를 사용한다. 본인 계정에서 실행하는 다른 브랜치·worktree에서도 같은 보관소를 사용하므로 한 목록으로 볼 수 있다. 로컬 기본은 현재 프로젝트의 artifacts/models다.

서로 다른 서버 계정은 보관소가 자동 공유되지 않는다. 이 경우 허가된 공유 경로를 LEWM_MODEL_STORE로 지정하거나 보존 묶음을 같은 저장소로 복사해야 한다. 별도 동기화 서비스는 이번 범위에 없다.

```bash
export LEWM_MODEL_STORE="$HOME/workspace/model-store"
python -m memorymaze_lewm models
python -m memorymaze_lewm models --verify
```

`models`는 현재 보관된 버전과 평가 수를 보여준다. `--verify`는 모든 파일 hash를 다시 확인하므로 큰 모델이 많으면 시간이 걸린다. 학교에서는 이 계산도 Job으로 수행한다.

## 기존 실험 등록

```bash
# 원래 checkpoint 경로가 유효한 장비에서 실행
python -m memorymaze_lewm model-scan --runs runs

# 다른 장비에서 옮긴 모델은 실제 경로를 직접 지정
python -m memorymaze_lewm model-archive \
  --model-id r-lewm \
  --checkpoint /actual/path/inference.pt \
  --probe /actual/path/probe.npz \
  --metrics /actual/path/metrics.json
```

직접 등록도 metrics의 checkpoint hash와 다르면 거부한다. checkpoint만 먼저 등록하려면 probe/metrics를 둘 다 생략한다. 둘 중 하나만 지정하는 것은 거부한다.

등록은 원본을 읽고 별도 보관소로 복사한다. 일반 Git에는 가중치·원본 NPZ를 커밋하지 않는다. 이 자동 보존 기능은 GitHub Release 업로드나 원격 백업까지 수행하지 않는다. 서버 장애에 대비한 외부 백업은 별도로 해야 한다.

## 팀원 적용 순서

1. 관리 기능 PR을 main에 통합한다. main은 관리자 확인 후 병합한다.
2. 팀원은 main 변경을 자기 브랜치에 반영한다. 실행 중 Job의 코드·결과는 바꾸지 않는다.
3. 모델 구현은 고유 모듈/factory/config로 추가한다. 다른 모델 구현·기존 config를 교체하지 않는다.
4. 새 코드의 train→export→rollout→probe를 실행하면 자동 보존된다.
5. 이미 학습한 모델은 model-scan으로 한 번 등록한다.
6. 모델 구조·데이터·평가 공통 변경은 PR로 확인하고, 재실행은 새 run 폴더를 사용한다.

이 기능이 아직 반영되지 않은 팀원 브랜치/기존 Job은 자동 등록되지 않는다. 해당 산출물은 scan으로 등록할 수 있다. 새 경험 Probe도 checkpoint hash와 probe_sha256를 metrics에 기록하고 archive_model을 호출하면 같은 보관소를 사용한다.

## 복원

등록한 inference.pt와 짝 evaluations/.../probe 파일을 함께 사용한다. 정확한 모델 코드는 기록된 commit 또는 source.zip에서 복원한다. legacy source 미확인 표시는 가중치가 보존됐다는 뜻이지 다른 코드에서 바로 재현된다는 보장이 아니다.

보관소 목록은 로컬/서버 조회다. 팀원의 서로 다른 Git 브랜치가 자동 병합되거나 모든 가중치가 GitHub에 게시된 것으로 해석하지 않는다.

개인 스크립트가 공통 export/probe를 호출하지 않으면 자동 등록되지 않는다. CLI model-archive 또는 archive_model을 명시적으로 사용한다. 팀 공유용 요약은 [TEAM_MODEL_MANAGEMENT.md](TEAM_MODEL_MANAGEMENT.md)를 참고한다.
