# 팀 개발·모델 배포 절차

## 최종 구조

GitHub 코드 저장소는 실행 방법과 모델 구현을 보존한다. 서버 model-store는 실험 직후 결과를 자동 보존한다. GitHub Release는 완료된 모델 묶음을 팀 전체에 배포한다. 서버에만 두고 공유가 완료됐다고 하지 않는다.

```text
main 최신 코드 → 개인 feature branch → 모델별 코드/config 추가
→ 테스트·학습·모델별 Probe 평가 → model-store 자동 보존
→ PR 검토·코드 버전 확정 → 배포 ZIP 검증
→ GitHub Release 공개 → 팀원 다운로드·복원 확인
```

main 병합은 저장소 소유자가 수행한다. 현재 완료 모델은 검증된 feature commit에 Release tag를 연결해 우선 공유할 수 있다. 이 경우 main에 합쳐졌다고 표현하지 않는다.

## 1. 개발 시작

- 각자 브랜치에서 작업하고 공통 관리 코드를 반영한다. 작업 중 변경을 보존한 뒤 main을 반영한다.
- 모델은 고유 모듈/폴더·config·model_id로 추가한다. 기존 모델 구현/config를 교체하지 않는다.
- 공통 데이터·전처리·평가를 유지한다. 공통 변경은 PR에서 명시한다.
- 다른 모델의 Probe 가중치를 공유하지 않는다. 같은 평가 기준으로 비교하며 모델별 Probe를 학습한다. Probe 구조까지 다르면 모델+Probe 조합의 결과임을 명시한다.

## 2. 실험

새 run 폴더에서 학습→export→rollout→위치 Probe를 수행한다. 새 경험 Probe는 완료 후 별도 평가로 추가한다. 실행하지 않은 평가를 완료로 표시하지 않는다.

공통 export/probe는 모델 보관소에 자동 등록한다. 개인 스크립트는 archive_model/CLI를 연결한다. 기존 모델은 model-scan으로 등록한다. 서로 다른 계정·서버는 허용된 공유 경로 또는 파일 전달이 추가로 필요하다.

## 3. PR 제출

모델ID/factory/config, 초기화·데이터·학습 예산, 검증 결과, run/보존 위치를 적는다. 코드·config·테스트·보고서를 올리고 가중치를 일반 Git 커밋에 추가하지 않는다. 다른 모델의 상태를 변경하지 않았는지 확인한다.

## 4. 팀 배포 ZIP 생성

확정된 코드를 commit하고 깨끗한 Git 작업 공간에서 실행한다. 학교에서는 다음 명령도 CPU Job으로 제출한다.

```bash
bash scripts/cluster_run.sh -m scripts.package_models \
  --store "$HOME/workspace/model-store" \
  --out artifacts/releases/새배포이름
```

이 명령은 다음을 수행한다.
- 기존 보관 파일 hash 검사.
- 추론 가중치·설정·완료 Probe·결과를 모델/seed별 ZIP으로 생성.
- optimizer/RNG 제외, metadata의 개인 절대 경로 정리. 원본 보관소는 수정하지 않는다.
- 원본/배포본 모델 tensor 및3-step 예측 일치, 위치 Probe 출력 확인.
- 모델 목록·README·SHA256SUMS 생성. 미완성 경험 Probe는 완료 산출물로 포장하지 않는다.

여러 평가가 있으면 evaluations 하위에 각각 포함한다. 위치 평가가 하나인 현재 모델 묶음은 편의를 위해 최상위 probe.npz/metrics.json도 제공한다. 미래에 경험 Probe를 추가할 때는 평가 종류를 명시하고 실제로 완료된 파일만 등록한다.

계산 노드에 Git이 없을 때는 Git이 있는 장비의 동일 commit에서 `python -m scripts.source_snapshot --out execution/source-snapshot.json`으로 파일 hash 목록을 만든다. 같은 코드 checkout에 이 파일을 전달한 뒤 패키징 명령에 `--source-snapshot execution/source-snapshot.json`을 추가한다. 실제 소스 파일이 하나라도 다르면 패키징을 거부한다. 단순히 코드 버전 문자열만 지정해 확인을 생략하지 않는다.

## 5. GitHub Release 게시

- tag는 복원 검증한 코드 commit을 가리킨다. 학습 당시 source가 없는 legacy 모델을 이 commit에서 학습했다고 소급 주장하지 않는다.
- 먼저 Draft Release에 ZIP·MODEL_INDEX.json·SHA256SUMS.txt·README_KO.md를 업로드한다.
- 원본 NPZ·계정·개인키·임시 파일을 포함하지 않는다. 데이터는 기존 공식 획득 안내를 제공한다.
- 첨부 목록/크기/hash를 대조하고 실제 GitHub 다운로드로 checksum·ZIP 내용·복원을 확인한다.
- 검증 후 공개하고 단체 채팅에는 Release 링크 하나와 포함 모델/미포함 평가를 알린다.
- 같은 tag/asset을 덮어쓰지 않고 변경 시 새 Release로 배포한다.

Release 게시 자체는 자동 서버 보존과 별개로 담당자가 수행한다. GitHub 인증은 Mac의 gh 등 로컬 인증을 사용하고 서버에 토큰을 복사하지 않는다.

## 6. 팀원 사용

1. Release가 가리키는 코드 버전을 받는다.
2. 원하는 모델/seed ZIP을 내려받아 푼다.
3. SHA256SUMS로 확인한다.
4. 같은 묶음의 inference.pt와 Probe를 사용한다. 모델 사용을 위한 재학습은 불필요하다.
5. 데이터가 필요하면 baseline500-v2 Release의 data-access 안내를 따른다.

## 역할 분리

- 각 모델 담당자: 구현·실험·자기 모델용 Probe·결과 보존·PR.
- 저장소 관리자: 공통 규약·병합·Release 코드/모델 일치 확인.
- 배포 담당자: 묶음 생성·검증·GitHub 게시·팀 공지.

구체적인 보존 명령은 MODEL_ARCHIVE.md, 팀원 적용 안내는 TEAM_MODEL_MANAGEMENT.md, 성원 모델 상태는 SEONGWON_MODEL_MANAGEMENT.md를 참고한다.
