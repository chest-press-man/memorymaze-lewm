# 팀원이 AI로 작업할 때

## 저장소에 있는 지침

- AGENTS.md: 팀 공통 AI 지침. 모델/Probe 경로 보존, 공통 변경, PR, 검증, artifact와 Release 규칙.
- CLAUDE.md: 같은 AGENTS.md를 import하는 Claude Code 진입 파일. 별도 규칙 사본을 만들지 않는다.
- TEAM_GIT_RULES.md: 사람이 읽는 상세 Git/모델 공존 규칙.

지침은 실제 main/자기 브랜치에 파일이 있어야 읽힌다. PR만 생겼다고 기존 팀원 브랜치나 실행 중 AI 세션에 자동 반영되지는 않는다. main 병합 후 작업 상태를 보존한 뒤 브랜치에 반영하고 새 세션을 시작하거나 명시적으로 다시 읽게 한다.

## AI에게 첫 요청

아래 문장을 작업 요청 앞에 붙이면 도구의 자동 로딩 여부와 무관하게 의도를 명확히 전달할 수 있다.

```text
먼저 저장소 루트 AGENTS.md와 docs/TEAM_GIT_RULES.md를 읽고 그 규칙에 따라 작업해.
현재 브랜치와 변경사항을 확인하고 다른 모델·Probe·진행 중 작업을 보존해.
이번 작업 대상 모델/Probe의 기존 경로를 확인한 뒤 필요한 파일만 수정하고,
공통 파일 변경 이유와 검증 결과를 보고해. main 자동 병합은 하지 마.
```

## 확인할 점

- AI에게 읽은 지침 경로와 이번 변경 대상 모델/파일을 먼저 짧게 정리하게 한다.
- Claude Code는 CLAUDE.md의 @AGENTS.md import로 같은 파일을 참조한다. 환경에 따라 지침 로딩 설정이 다를 수 있으므로 시작 시 실제 로딩을 확인한다.
- 다른 AI 도구는 AGENTS 지원 여부가 다르므로 위 시작 문구를 사용한다.
- AGENTS/CLAUDE는 작업 지침이다. GitHub 권한·branch protection 같은 강제 차단 장치를 대신하지 않는다. 소유자 병합 방침은 저장소 설정과 PR 검토에서도 유지한다.

Claude import 방식 근거: https://code.claude.com/docs/en/memory#import-additional-files
