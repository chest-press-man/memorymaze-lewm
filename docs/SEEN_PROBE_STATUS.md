# 빨간 공 관측 경험(seen) Probe — 상태 (2026-11-30)

> 최신 결과는 아래 **v2** 절. v1은 소표본 pilot 기록.

계획: `docs/superpowers/plans/2026-11-29-red-ball-seen-probe.md`. 브랜치 `feat/red-ball-seen-probe` (base `ded2212`, 미커밋·미푸시).

## 정의
- `seen_label = OR(초기 입력 RGB 3장의 검수된 가시성)`, h1..h50 고정. 미래 영상·target_color·미입력 prefix 무관.
- h0 = 마지막 초기 화면의 Encoder latent(진단용). h4부터 Predictor 문맥 3개가 모두 예측 latent(테스트로 확인).
- Probe: 표준화(train-only, 가중) → `Linear(192,1)` → sigmoid "봤음 score". 193 파라미터.
  가중치: 클래스 0.5씩, 클래스 안에서 episode→segment→horizon 균등. Adam lr 1e-2, full batch, 최대 1000 epoch,
  10 epoch마다 probe_val BCE로 checkpoint 선택, λ∈{1e-4,1e-3,1e-2}, seed 42, float64, threshold 0.5.

## 데이터 (기존 split 유지, 새 manifest)
- 후보: red pixel(테두리 2px 제외) **+ 공 기하(targets_vec 전방·시야각) + line_of_sight**. red pixel 단독은 빨간 벽을 대량 오검출해 폐기.
  음성은 "공이 기하적으로 안 보임"(빨간 벽 허용 → 벽 색 교란 완화). episode당 클래스별 1구간, 두 클래스 같은 목표 시작 시점 근처.
- 검수: **AI 시각 검토(Claude), 사람 검수 아님**. 원본+마스킹 입력 접촉표 17장, 156후보 → 승인 140, unknown 16(대부분 빨간 벽 앞 구분 불가 양성).

| split | 양성 구간 | 음성 구간 | source episode | 시작 위치(음/양 평균 비율) |
|---|---:|---:|---:|---|
| probe_train | 25 (마지막 장 보임 12 / 앞 1·2장만 13) | 31 | 32 | 0.58 / 0.57 |
| probe_val | 11 (7 / 4) | 16 | 16 | 0.38 / 0.42 |
| test | 27 (14 / 13) | 30 | 30 | 0.43 / 0.45 |

## 결과 (Job1775 GPU 추론+학습, Job1776/1777 CPU 평가·진단)
서버 테스트 51 passed, 1 skipped(기존 skip). 두 모델 모두 λ=1e-2, epoch 10 선택(= 사실상 첫 평가 시점; 이후 val BCE 악화).

| 모델 | split | Recall | FPR | BAcc h1-50 | AUROC h1-50 | BAcc h20/30/40/50 | AUROC h20/30/40/50 | BAcc CI95(장기, episode bootstrap) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Control | val | .496 | .534 | .481 | .448 | .515 | .466 | – |
| B | val | .509 | .556 | .476 | .457 | .522 | .493 | – |
| Control | test | .478 | .462 | .508 | .485 | .517 | .472 | [.43, .60] |
| B | test | .494 | .428 | .533 | .522 | .538 | .513 | [.46, .62] |

항상 '봤음' 기준선: BAcc 0.5. 두 모델 모두 우연 수준이며 차이는 CI 안.

진단(h0, 마지막 장에 공이 보인 양성 vs 음성, 같은 Probe 규칙): train BAcc .77/AUROC .85, **val BAcc .64/AUROC .57~.58, val BCE .86(상수 .693보다 나쁨)**.
→ 현재 표본(학습 양성 12~25)에서는 관측 시점 latent에서도 일반화되는 선형 판독이 성립하지 않음. rollout 중 소실 여부는 판단 불가.

## 해석 한계
- 선형 판독 가능성만 다룸. 실패 ≠ 정보 소실(표본 부족·관측 판독 실패가 우선 원인). score는 보정된 확률 아님.
- 검수는 AI 시각 검토. 빨간 벽 앞 작은 공은 unknown 처리해 양성이 "구분 쉬운" 쪽으로 편향 가능.

## 산출물 위치
- 로컬(gitignored): `execution/seen_v1/` — candidates*/(접촉표), review_decisions_v2.json, seen_manifest_v2.json, server_runs/seen_v1/(latent·probe·metrics·그림).
- 서버: `~/workspace/lewm-seen-probe-20261130/{inputs,runs/seen_v1}`.
- Hash(sha256 앞 16): manifest `a1f0fe49b6a32917`, decisions `fc8992277b123107`, candidates `7c9b3e9d4e5b6391`,
  control ckpt `02d5365ae0081f43`, B ckpt `f74efbefa5c142ee`, control probe `9ef6f7eb39a351b2`, B probe `cd4107d30773a54e`.
  world-model state hash는 추출 전후 동일 검증(provenance.json).

## 재실행
```
# 로컬(가벼움): 후보·접촉표, 검수 반영
python -m memorymaze_lewm.seen_probe candidates --splits DATA/splits.json --out OUT/candidates --probe-train 32 --probe-val 16 --test 30
python -m memorymaze_lewm.seen_probe review --candidates OUT/candidates/candidates.json --decisions DECISIONS.json --out OUT/seen_manifest.json
# 서버(jobsubmit만)
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-01:00:00 bash scripts/seen_probe_batch.sh pilot SPLITS RUNS_FULL_V1 MANIFEST NEW_OUT cuda
jobsubmit -c 3 -m 12G -t 0-00:30:00 bash scripts/seen_probe_batch.sh test SPLITS RUNS_FULL_V1 MANIFEST NEW_OUT cpu
```

## 다음 단계 후보
1. 검수 표본 확대(기존 probe_train 300 / probe_val 100 episode 범위): 관측 판독(h0)이 val에서 먼저 성립하는지 확인한 뒤에만 rollout 곡선 해석.
2. 그래도 h0 판독이 안 되면 latent 차원 대비 표본 문제인지, 투영 latent에 공 정보가 약한지 분리(기존 좌표 Probe와 동일 구간 비교).

---

# v2 (2026-11-30, 사용자 승인: A 방식 + 개선안 1·2·3·4)

## 변경
1. **표본 확대**: 기존 probe_train 300 / probe_val 100 / test 200 episode 전체에서 episode당 클래스별 1구간.
2. **자동 엄격 후보 + 10% 표본 시각 검수**: 양성 프레임 = 공 투영 위치 창(예상 열·바닥 쪽) 안 red px≥40, 거리≤3.5칸, 시야각, LOS.
   전체 화면 red px 기준은 빨간 벽 오검출이 많아 폐기. 창 규칙은 v1 AI 검수 프레임으로 보정(보인 프레임 70% 포착, '공 없음' 프레임 오채택 0, unknown 2).
   음성 = 3장 모두 공이 기하적으로 안 보임(빨간 벽 허용).
   표본 120(split×class 층화, seed 42) AI 시각 검수: 양성 2/60, 음성 4/60 불일치(음성 2건은 실제 공 보임) → 해당 구간 제외.
   **검수 상태: 대부분 auto_strict(시각 미확인), 10%만 AI 시각 검수. 사람 검수 아님.** 미검수 음성 오류율 ≈7% 추정.
3. **Probe 설정**: lr 1e-3, 매 epoch val BCE 평가, 최대 2000 epoch, λ∈{1e-4,1e-3,1e-2,1e-1,1}. 나머지 동일.
4. **해석 기준점 h1~h3**(Predictor가 실제 3장 latent를 모두 본 직후) vs h20/30/40/50 차이를 episode bootstrap으로 보고. h0는 별도 진단.
5. 난이도 분리: 앞 1·2장만 보임 vs 마지막 장 보임, 공 거리 near/far(중앙값 분할).

## 데이터 (seen_manifest v2: 1193 승인 / 1199 후보)
| split | 양성(마지막 장 보임/앞 장만) | 음성 | episode | 시작 위치 평균(음/양) |
|---|---|---:|---:|---|
| probe_train | 300 (155/145) | 296 | 300 | 0.481 / 0.478 |
| probe_val | 100 (54/46) | 100 | 100 | 0.455 / 0.458 |
| test | 197 (106/91) | 200 | 200 | 0.460 / 0.491 |

## 결과 (Job1919 GPU 추출·학습, Job1922 CPU 평가·진단; 서버 테스트 54 passed/1 skip, 후속 21 passed)
선택: Control λ=1, epoch 142 / B λ=1, epoch 1706. val BCE 0.6932 / 0.6925 (상수 0.6931과 거의 같음 → 판독 신호 약함).

| 모델 | split | AUROC h1–3 [CI] | BAcc h1–3 | AUROC h1–50 [CI] | AUROC h20/30/40/50 | AUROC 장기−h1–3 [CI] |
|---|---|---|---:|---|---:|---|
| Control | val | .639 [.563, .713] | .610 | .515 [.46, .57] | .474 | [−.254, −.077] |
| B | val | .641 [.568, .716] | .603 | .521 [.47, .57] | .477 | [−.254, −.081] |
| Control | test | .645 [.593, .700] | .603 | .535 [.50, .57] | .513 | [−.193, −.071] |
| B | test | .648 [.596, .701] | .609 | .541 [.51, .58] | .522 | [−.183, −.067] |

test 표(BAcc/AUROC): h1 .61/.65 · h3 .60/.64 · h5 .58/.63 · h10 .52/.54 · h20 .50/.52 · h30 .52/.51 · h40 .53/.53 · h50 .51/.50 (Control; B 거의 동일).
h1–50 평균 recall/FPR(test): Control .486/.444, B .489/.436. 항상 '봤음' 기준선 BAcc .5.

진단 h0(마지막 장에 공 보인 양성 vs 음성, 관측 latent 전용 Probe): **val AUROC .72, BAcc .66**(train .76/.70). v1(.57)과 달리 표본 확대 후 관측 판독은 일반화됨.
난이도(test, h1–50 평균 AUROC): 마지막 장 보임 .55 / 앞 장만 .52~.52, near .53 / far .54~.55 — 장기 평균이 우연 수준이라 분리 효과 작음.

## 해석 (선형 판독 가능성에 한정)
- 관측 latent(h0)에는 '공 보임'이 선형으로 어느 정도 읽힘(AUROC .72).
- 예측 latent에서는 h1~h5에서 약하게 읽히고(AUROC ≈ .64, CI 하한 > .5), h10 무렵 감소, h20 이후 우연 수준. 장기−초기 차이 CI가 0 미만(두 모델, val·test 모두).
  → "rollout이 진행되면 '봤음' 경험의 선형 판독 가능성이 사라진다"는 패턴. 인과적 기억 소실 증명 아님. 비선형·다른 표현에서의 잔존 가능성 배제 못 함.
- pooled Probe는 h1–50을 하나의 경계로 학습해 강한 L2가 선택됨(train BAcc .55). score 분리는 0.51 vs 0.48로 작고 보정 확률 아님.
- Control과 B는 모든 지표에서 차이 없음(CI 겹침).
- 한계: 10%만 시각 검수, 미검수 음성 일부에 실제 공(추정 ≈3~7%) → 양성·음성 차이를 과소평가 방향. AI 검수.

## 산출물 (v2)
- 로컬(gitignored) `execution/seen_v2/`: candidates/(후보·표본 접촉표 12장), candidates_rejected_rule/(폐기된 전체 화면 규칙 후보), spot_check_decisions.json, seen_manifest.json, server_runs/seen_v2/.
- 서버 `~/workspace/lewm-seen-probe-20261130/{inputs_v2,runs/seen_v2}`.
  `runs/seen_v2/*/probe/metrics_far.*`는 변수명 버그로 이름이 잘못 저장된 val 평가 파일(내용은 val). 정상본은 `*/eval_val/`.
- Hash 앞 16: manifest `6d601e31e6e7c034`, control probe `ecaaa129a3bf7bd0`, B probe `b3c4c52d0694fe26`, ckpt·world-model state hash는 v1과 동일.

## 재실행 (v2)
```
python -m memorymaze_lewm.seen_probe candidates --splits DATA/splits.json --out OUT/candidates --strict --sheet-fraction 0.1
python -m memorymaze_lewm.seen_probe review --candidates OUT/candidates/candidates.json --decisions SPOT.json --out OUT/seen_manifest.json --auto
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-01:30:00 bash scripts/seen_probe_batch.sh pilot SPLITS RUNS_FULL_V1 MANIFEST NEW_OUT cuda
jobsubmit -c 3 -m 12G -t 0-01:00:00 bash scripts/seen_probe_batch.sh test SPLITS RUNS_FULL_V1 MANIFEST NEW_OUT cpu
```

## v2 후속: Probe 한계인지, 정보 소실인지 (capacity check)

질문: h20 이후 AUROC ≈ 0.5는 Probe가 약해서인가, latent에 정보가 없어서인가?

계획 (결과 보기 전에 고정, 2026-12-01):
- 같은 v2 latent·split·가중치·train-only 표준화·val BCE 선택. test는 선택에 사용하지 않음.
- 조건 (Control, B 각각)
  1. `per_h_linear`: h1~h50 각 horizon마다 별도 Linear Probe (L2 1e-4~1)
  2. `per_h_mlp`: h1~h50 각 horizon마다 별도 MLP Probe (192→64→1, ReLU, L2 1e-4~1e-1)
  3. `pooled_mlp`: h1~h50 통합 MLP Probe
  4. 양성 대조 `h0_linear`/`h0_mlp`: 실제 마지막 초기 화면 latent (양성 = 마지막 장에 공 보임)
- Adam lr 1e-3, 최대 2000 epoch, 매 epoch val 평가. 에피소드 bootstrap 1000회.
- 판정 기준
  - **Probe 한계였음**: 어느 조건이든 test 장기(h20/30/40/50) 평균 AUROC 95% CI 하한 > 0.55
  - **정보 소실 지지**: 세 조건 모두 장기 평균 AUROC CI가 0.5를 포함(또는 상한 < 0.6)하고, 양성 대조(h0) test AUROC CI 하한 > 0.6 (Probe가 정보가 있을 때는 읽어냄)
  - 그 외: 판정 보류
- 실행: `scripts/seen_probe_capacity.py`, 서버 CPU Job 1999.

결과 (Job 1999, CPU, 서버 테스트 22 passed; test AUROC [95% CI]):

| 조건 | Control h1~3 | Control 장기 | B h1~3 | B 장기 |
|---|---|---|---|---|
| 기존 통합 Linear | .645 | .513 | .648 | .522 |
| 걸음별 Linear | .676 [.62,.73] | .486 [.45,.52] | .676 [.62,.73] | .504 [.47,.54] |
| 걸음별 MLP | .672 [.62,.72] | .499 [.47,.53] | .671 [.62,.72] | .514 [.48,.55] |
| 통합 MLP | .631 [.58,.69] | .513 [.48,.55] | .635 [.59,.69] | .520 [.48,.56] |
| 양성 대조 h0 Linear / MLP | .781 / .781 [.73,.83] | | .782 / .780 [.73,.84] | |

판정: **정보 소실 지지** (사전 기준 충족). 세 조건 모두 장기 CI가 0.5를 포함하고 상한 < 0.56, 양성 대조 CI 하한 > 0.72.
더 유연한 Probe(걸음별, 비선형)는 초반(h1~3)을 약간 올리지만 장기는 그대로 0.5. 한계: MLP 1종(은닉 64)만 확인, 라벨 한계는 v2와 동일.
결과 파일: `execution/seen_v2/server_runs/seen_v2/{control,b}/capacity/capacity.json`.

## Probe 파이프라인 검증 (sanity check)

질문: 우리 Probe 코드·학습·지표 계산 자체가 올바르게 동작하는가? (실제 v2 latent 사용, 기존 `fit_probe` 그대로)

계획과 판정 기준 (결과 보기 전 고정, 2026-12-01):
- **A. 라벨 섞기 (누출 검사)**: train·val 라벨을 에피소드 단위로 무작위로 섞고 학습 → test(진짜 라벨) h1~3 AUROC CI가 0.5를 포함하면 통과. 섞은 라벨로도 맞히면 정보 누출/버그.
- **B. 신호 심기 (감도 검사)**: 실제 latent의 양성 구간에만 h20~h50에서 무작위 방향 u로 d'·σ_u 만큼 이동을 심음 (모든 split 동일 규칙). 이론 AUROC = Φ(d'/√2): d'=0.5 → 0.64, d'=0.25 → 0.57. d'=0.5에서 장기 AUROC CI 하한 > 0.55이면 통과. 장기 신호가 있으면 우리 Probe가 찾아낸다는 뜻.
- **C. 지표 계산 검사**: 우리 가중 AUROC와 독립 계산(비가중 Mann-Whitney)의 차이가 모든 horizon에서 < 0.02면 통과.
- **D. 학습 적합 확인 (참고)**: 메인 Probe의 train AUROC를 horizon별로 보고.
