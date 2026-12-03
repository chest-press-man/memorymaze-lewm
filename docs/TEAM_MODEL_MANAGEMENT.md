> 최신 팀 규칙은 [TEAM_GIT_RULES.md](TEAM_GIT_RULES.md)를 따른다. 핵심은 모델·Probe 구현의 공존이며, 공통 학습 코드 사용을 강제하지 않는다.

# 팀 모델 관리 방식 및 적용 안내

## 목적

팀원별 브랜치는 개발 공간으로 유지한다. 모델별 코드/config를 덮어쓰지 않고, 학습된 모델과 짝 Probe·결과를 별도 보관한다. 공통 보존 기능이 main에 병합된 뒤 각자 브랜치에 반영해야 새 실험에 자동 적용된다.

## 담당별 할 일

### 공통 관리

- main에는 공통 학습·전처리·평가 및 모델별 독립 모듈을 PR로 통합한다.
- main 직접 push나 자동 병합은 하지 않는다.
- 가중치·원본 데이터·접속 정보를 일반 Git 커밋에 올리지 않는다.
- 관리자만 병합한다는 기존 팀 방침을 유지한다. 이 기능은 GitHub 권한/보호 규칙을 바꾸지 않는다.

### 각 팀원

1. main의 관리 기능을 자기 브랜치에 반영한다. 작업 중 변경을 먼저 보존하고 충돌은 확인한다.
2. 모델마다 고유 model_id를 학습 config에 적는다. 예: lewm, lewm-dense, r-lewm, juno, slot-jepa. 기존 config와 다른 팀원 모듈을 교체하지 않는다.
3. 가능하면 공통 train/export/rollout/probe를 재사용한다. 모델 전용 학습·평가 구현도 허용한다. export 후 가중치가 등록되고 probe 완료 후 짝 Probe와 결과가 추가된다.
4. 개인 학습/평가 스크립트가 공통 명령을 우회하면 자동 등록되지 않는다. 이 경우 아래 직접 등록을 실행하거나 동일 archive_model 함수를 호출한다.
5. 완료 모델은 model-store에서 조회·검증한다. 재실행은 항상 새 run 경로를 사용한다.

## 자동 보존되는 것

모델ID/가중치SHA별로 가중치·모델 config·학습 config·코드 출처를 보존한다. 같은 모델에 Probe/결과가 바뀌면 별도 평가 버전으로 추가한다. 원래 결과 파일을 이동하거나 덮어쓰지 않는다.

깨끗한 학습 commit이 확인되면 source.zip도 보관한다. 예전 기록이 없거나 수정된 코드로 학습한 경우 미확인/재개 이력을 명시한다. 예전 모델을 현재 코드로 만들었다고 추측하지 않는다.

새 평가 metrics에는 checkpoint hash와 probe_sha256를 기록한다. 원래 모델 또는 Probe와 hash가 다르면 잘못된 결합을 거부한다. 예전 metrics에 Probe hash가 없으면 legacy-unverified로 구분한다.

## 팀원이 쓸 명령

학교에서는 다음 Python 명령들을 jobsubmit으로 제출한다. 로그인 서버에서 직접 계산하지 않는다. cluster_run.sh가 공통 보관소를 설정한다.

```bash
# 모델 목록
bash scripts/cluster_run.sh -m memorymaze_lewm models

# 파일 무결성까지 검사
bash scripts/cluster_run.sh -m memorymaze_lewm models --verify

# 예전 결과를 한 번 등록
bash scripts/cluster_run.sh -m memorymaze_lewm model-scan --runs runs

# 개인 스크립트/이동된 파일 직접 등록
bash scripts/cluster_run.sh -m memorymaze_lewm model-archive \
  --model-id my-model \
  --checkpoint /actual/path/inference.pt \
  --probe /actual/path/probe.npz \
  --metrics /actual/path/metrics.json
```

직접 등록 checkpoint는 기존 프로젝트 schema인 model/model_config/config 등을 사용한다. 별도 형식을 사용하는 팀원은 공통 export schema로 변환해야 한다. 이 기능이 임의의 외부 checkpoint 포맷을 자동 추론하지는 않는다.

서버 기본 보관소는 계정의 `$HOME/workspace/model-store`다. 다른 계정·서버까지 자동 공유되는 것은 아니며, 필요한 경우 허용된 공유 경로를 LEWM_MODEL_STORE로 지정한다. 보존 기능은 서버 밖 백업이나 GitHub Release 업로드와 별개다.

## GitHub와 연결

코드/설정/문서는 모델별 feature branch와 PR로 공유한다. 모델 보관소 경로나 Release 위치와 hash를 PR에 남긴다. 새 PR 템플릿에 model_id/factory/config/검증/보존 위치를 적을 수 있다. 브랜치만 모델 저장소로 사용하지 않는다.

상세 동작과 복원법: [MODEL_ARCHIVE.md](MODEL_ARCHIVE.md).
