# 팀 모델 공유 완료 기록

공개 Release: https://github.com/chest-press-man/memorymaze-lewm/releases/tag/team-models-20261201

## 포함 범위

기존 LeWM baseline seed42, 추가 학습 Control seed42/43/44, Spatial Pooling A seed42, Dense B seed42/43/44, 결합 C seed42의 총9개 버전이다. 현재 확보·검증된 산출물이며 다른 팀원의 미제출 모델까지 포함됐다는 뜻은 아니다. 새 관측 경험 Probe는 개발 중이라 미포함, 기존 상대 위치 Probe만 포함한다.

모델별 ZIP, MODEL_INDEX.json, checksum, 코드 파일 snapshot, 한국어 사용 안내와 팀 규칙 등15개 asset을 공개했다. ZIP 합계 약577.8MiB. 원본 dataset NPZ·서버 계정·개인키는 배포하지 않는다.

## 검증

- 코드 전체49 passed/1 외부 자산 의존 테스트 skipped.
- 패키징 CPU Job1998 정상 종료:9개 모델의 tensor 보존 및 원본/배포본3-step 추론 일치, 위치 Probe 출력 확인.
-9개 ZIP 모두 CRC·내부 manifest/hash·필수 가중치/Probe 파일·metadata 개인 경로 검사 통과.
- GitHub asset15개의 서버측 SHA256·크기를 로컬 배포 파일과 대조해 모두 일치.
- 인증 없이 실제 GitHub 다운로드한 Dense B seed42 ZIP checksum 확인, 배포 코드 snapshot과 파일 일치 검증, 같은 코드로 모델/Probe 복원 및 CPU3-step 추론 성공.

## 코드와 출처

배포 복원 코드 commit은68f511f87238554f26fdc3731457fdfe2c243f1a이다. main 자동 병합은 하지 않았다. 개인 경로·optimizer/RNG를 제거한 공개 가중치의 파일 hash는 원본과 달라질 수 있으나 tensor는 동일하고 양쪽 hash를 기록했다. legacy의 미확인 학습 source/과거 Probe 연결 상태를 소급 확정하지 않았다.

첫 패키징은 계산 노드에 Git이 없어 코드 출처 확인 단계에서 중단됐다. Git이 있는 장비에서 commit과 파일 hash snapshot을 만들고 계산 노드에서 실제 파일과 대조하는 방식으로 해결했다. 확인을 생략한 배포는 하지 않았다.

## 팀 운영 기준

목표는 각자 개발한 모델·Probe의 공존이다. 데이터/정답/평가기준·보존 규약을 맞추고 모델/Probe 구현은 독립 가능하다. Git은 PR 파일 경로를 병합할 뿐 자동 모델 폴더를 생성하지 않는다. 기존 고유 경로를 보존하고 공통 파일 변경만 추가 검토한다.

팀 사용 규칙: TEAM_GIT_RULES.md. 개발·학습·보존·Release 절차: TEAM_DEVELOPMENT_PROCESS.md. 공개 Release에 첨부된 운영 문서보다 최신 논의가 있으면 저장소의 최신 TEAM_GIT_RULES를 우선한다. 모델 자체의 효과와 모델+Probe 조합 효과는 구분해서 보고한다.
