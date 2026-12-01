# 빨간 공 관측 경험 Probe 구현 계획

2026-11-29 사용자 최종 정정: '세계에 빨간 공이 존재하는가'가 아니라 **모델이 episode에서 실제로 받은 관측 중 빨간 공을 한 번이라도 보았는가**. 기존 좌표 Probe 유지 + 별도 binary seen Probe 추가. 새 지표는 보았다는 경험의 선형 판독 가능성을 평가한다.

## 0. 범위와 기존 계획 정정

빨간 공 없는 세계·색 변경·시뮬레이터 재렌더링은 필요 없다. 원본 Memory Maze 영상에서 모델에게 제공할 초기 구간만 선정한다. 기존 world model 학습, 위치 Probe, 실행 중 seed 반복 Job1704는 바꾸지 않는다. 이번 작업은 계획 수정이며 아직 코드 구현·추론·학습을 수행하지 않았다.

## 1. 정답: 실제 입력 관측에 대한 누적 OR

일반식 seen_t = OR(visible_in_observation_0 ... visible_in_observation_t). 한번1이면 episode reset 전까지0으로 돌아가지 않는다. 단 observation은 실제로 모델에 입력한 영상만 뜻한다. 초기화 전 다른 구간의 관측은 포함하지 않는다.

현재 open-loop 실험의 모델 관측은 초기 RGB3장뿐이므로:

- y = OR(visible[t0-2],visible[t0-1],visible[t0]).
- horizon1..50의 label은 이 y로 고정한다.
- positive: 초기3장 중 최소1장에 빨간 공이 보였음. 예측 중 실제 영상에서 가려져도1.
- negative: 초기3장 모두 빨간 공이 보이지 않았음. 환경에 빨간 공이 있어도0. 원본 미래 영상에 공이 등장해도 모델에 주지 않으므로0 유지.
- 부분 노출도 사람이 공으로 판정할 수 있으면 positive 가능. 애매한 영상은 unknown으로 제외하고 개수를 보고한다. fully-visible3장 조건으로 요구를 바꾸지 않는다.

왜: 모델이 받지 않은 과거/미래를 정답에 섞으면 기억할 기회가 없는 사실을 묻게 된다. 색 존재/현재 가시성/관측 경험은 서로 다른 label이다.

## 2. reset·horizon0 주의

원본 NPZ episode와 모델 평가 episode(초기화한 구간)를 별도 ID로 저장한다. 동일 NPZ에서 두 구간을 선택해도 매번 adapter를 reset한다. 한 구간 전에 본 것을 다음 구간이 기억한다고 가정하지 않는다. 원본episode 전체를순차관측하며누적평가하려면 별도의 streaming 프로토콜이 필요하므로 이번범위에서 몰래도입하지 않는다.

현재 LeWMAdapter.initial_latent는 초기3장 중 **마지막 화면의 Encoder latent만** 반환한다. 그 자체가3장 모두를 요약한 history state는 아니다. 처음/두번째에만 공이 보인 양성의 h0 오분류를 '경험을 잊음'으로 해석하지 않는다.

- 주 평가 horizon1..50: Predictor가 초기3개 latent를 모두 활용한 첫 예측부터 판독.
- h0은 마지막 실제 화면의 관측 진단으로 별도 표시하고 positive_last_frame 여부로 구분한다. 필요 시 initial_token[3,D]를 저장해 각 관측의 시각적 판독만 따로 확인한다. concat192→576으로 주 Probe 입력을 바꾸지 않는다.
- h4부터 최근3개 문맥이 모두예측latent라는기존rollout불변식을 검증하고 그림에 표시한다.

## 3. 원본 데이터에서 양성/음성 확보

기존 approved segments는 양성으로 재사용할 수 있다. 음성은 기존 probe_train/probe_val/test 각각의 **동일한 원본 episode 집합**에서 새 초기3장 구간을 찾는다. split 이동/새 학습자료유입 없음. 기존 좌표 평가 manifest는 그대로 보존하고 별도 seen manifest를 만든다.

1. 기존 red_pixels(테두리제외)와 line_of_sight는 후보탐색만재사용.
2. positive 후보: 초기3장 중 적어도1장에 red 노출. negative 후보: 초기3장 모두 red pixel0. pixel0만으로진짜비가시가확정되는것은아니므로 검수.
3. reset/terminal boundary 없음, action정렬 유지,50-step길이확보.
4. 접촉표에 초기3장/표시할 미래 프레임을 올리고 초기3장의 visible 0/1/unknown을 사람이 확인. 원본뿐 아니라 실제테두리마스킹후모델입력도표시한다. 공노출이제거되는2px테두리에만있으면모델은보지못한것이므로원본RGB만보고positive로label하지않는다. 음성이 정말모델미관측인지, 목표색테두리/빨간벽오검출인지 검사.
5. 한 source episode의 모든구간과horizon은원래split에고정. source episode당우선class별1구간제한. 양/음성 origin이 전부후반/초반으로갈리지않도록 가능한범위에서시점분포와이동량을균형화하고 실제차이를기록한다. 동일horizon분포를유지.
6. 기존양성은3장모두공이보이는bias가있으므로 처음/두번째에만보이는양성도확보해별도성능을보고한다.

우선 pilot: probe_train에서20positive+20negative, probe_val에서각10개를목표로후보/검수. 확보수는아직미확인이고수량을맞추려고애매한구간을강제로label하지않는다. test는이단계에서설정선택에사용하지않는다. 통과후승인가능한기존split전체로확장하고클래스/episode수를공개한다. 다량구간을동일episode에서발췌해독립표본수처럼보고하지않는다.

### 원본 자료 사전 점검

기존 local train NPZ3개를 read-only로 확인했다. 초기3장 중 red>=12픽셀인 화면이1장이상인 positive후보/초기3장모두red0픽셀negative후보,50-step여유길이조건:

| source episode | positive 후보 window | negative 후보 window |
|---|---:|---:|
| 20220923T100000-1000 |149|784|
| 20220923T100002-1000 |91|818|
| 20220923T100003-1000 |676|269|

이 값은 서로겹치는 자동탐색 후보 수이며 독립episode수·정밀가시성정답·검수완료수·train/val/test전부의확보량이 아니다. 원본만으로양/음성후보생성이가능함을확인한수준이다. 해당파일의기존split역할을확인하기전에는seen학습/평가로편입하지않는다.

## 4. latent 생성: 모델 고정

기존load_adapter/rollout경계를재사용. 각구간마다reset→초기RGB3장+그사이action+미래기록action→z0/예측z1..z50. 미래RGB·visibility·seen_label·좌표·episodeID는모델입력금지.

기존양성latent는checkpoint/전처리/manifest/key가같을때만재사용가능. 음성 및새양성만추가추론. 새출력폴더사용. 같은manifest를LeWM과LeWM+DenseB 및추후메모리모델에공통적용.

저장필드: latent,seen_label,source_episode_id,eval_segment_id,origin,horizon,split,initial_visibility[3],positive_last_frame,review_status,real_future_visibility(후처리용),checkpoint/config/manifest hash.

## 5. 경험 분류 Probe

입력z[D]→Linear(D,1)→sigmoid score. 기존위치Probe와독립된head. D192이면193개파라미터. 모델별새head를fit하되구조/자료/λ/선택규칙동일.

- train의양성/음성 **예측h1..50**을pool해단일선형logisticProbe를학습. 주평가와다른의미인h0은훈련에서제외하고별도진단으로만사용.
- 각class에총가중치0.5를할당하고그class의sourceepisode에균등분배한뒤구간·horizon에균등분배한다. class안에서한episode의많은구간이학습을지배하지않게함.
- train에서만표준화fit. PyTorch binary cross entropy+L2. seed42/고정optimizer·최대epoch를config에저장. λ후보1e-4/1e-3/1e-2와학습checkpoint는probe_val BCE로만선택.
- 평가중head고정,world-model gradient없음. horizon/action/episodeID는classifier입력아님.
- threshold는우선0.5로고정. score는보정된실제확률이나기억잔량%라고말하지않음.
- pooledProbe를쓰는이유:초기화면만본head의미래표현분포변화를기억소실로오해하지않고,기존위치Probe와비슷한조건으로전체rollout의선형판독을확인하기위함. 강한MLP로새추론능력을추가하지않음.

## 6. 주 평가와 그림

| 지표 | 의미 |
|---|---|
| positive recall | 봤던경험을봤다고읽는비율 |
| false positive rate | 안봤는데봤다고읽는비율 |
| balanced accuracy | 양/음성정답률평균. 항상봤음이면0.5 |
| AUROC | score의양/음성구분. 상수score이면0.5 |
| 두클래스평균score | rollout중분리가좁아지는지표시 |

h1/3/5/10/20/30/40/50표,1..50곡선. h4 경계표시. primary1..50평균과long20/30/40/50평균을설정고정후산출. 초기관측형태(마지막장노출여부),실제미래visibility에따른표는보조표로분리. 미래visibility로seen_label을바꾸지않음.

항상1/항상0dummy와비교. 양성recall만주장하지않는다. 전체test표본을사용하고모델별잘맞춘초기구간만골라서로다른test를만들지않는다.

episode마다metric기여를균등하게하고CI는sourceepisode단위bootstrap. 동일NPZ내서로다른구간과50step을독립표본으로세지않음. 모델간같은구간/key/cohort사용. 새모델과기존모델점수를학습시점/데이터차이없이비교.

위치Probe결과는기존approved양성benchmark에서그대로유지. 새경험평가음성에빨간공위치정답을억지로붙여기존결과에섞지않음.

## 7. 구현 순서·왜 이 순서인가

1. 새seen manifest 및검수표부터만든다. 잘못된정답을만든뒤classifier를잘학습하는낭비를막기위함.
2. pilot양/음성확보수·가림검수·episode split확인. 현재자료로되는지를먼저확인한다.
3. 추가latent추론. label만으로는head를만들수없고,음성의실제모델출력이필요하다. 새worldmodel학습은없음.
4. 새memorymaze_lewm/seen_probe.py+tests/test_seen_probe.py. 기존probe.py/좌표pipeline은바꾸지않고표준화·logistic·평가추가.
5. CLI seen-probe --latents NEW_PATH --out NEW_PATH. 기존형식과충돌하지않는별도출력.
6. 합성자료테스트후pilot학습·validation. 구분이안되면label/관측판독/표현/학습을점검하고test점수로설정조정하지않음.
7. 승인자료확장·LeWM/DenseB공통평가. seed반복은기존Job완료후같은manifest로적용.

산출물:seen_manifest.json,review_contact_sheets,review_decisions.json,latent.npz,probe.pt,standardizer/config,metrics.json/csv,score_curve.png,report.md. 각파일출처/hash추적.

## 8. 필수 테스트

- 초기[0,1,0]→label1,초기[0,0,0]→0;positive는미래hidden이어도1,negative는실제미래visible이어도0.
- segment reset시label초기화,입력받지않은원본prefix가label을바꾸지않음.
- ambiguous초기review는candidate제외. 목표색target_color를봤음정답으로쓰지않음.
- 같은sourceepisode가split을넘으면fail;각trajectoryh1..50완전성/중복/label불변검사.
- initial_latent가last-image Encoder출력임을기록하고초기앞2장만본양성의h0를history기억검사로쓰지않음.
- h4predictorcontext가3개모두예측latent,adapter에미래RGB/GT가들어오지않음,episode reset보장.
- 상수봤음classifier BAcc.5/FPR1/recall1;분리가능한합성latent정답과score검산.
- train-only표준화/validation-only선택,worldmodelstate hash불변,저장재로딩일치,출력폴더덮어쓰기거부.

## 9. 일정과 해석

원본데이터재사용이므로이전존재분류안의시뮬레이터구축은제외한다. 작업예산은후보·검수반나절,코드·검증·pilot반나절을첫계획으로잡고실제음성확보수/20구간추론시간을측정해갱신한다. 장시간worldmodel재학습은없다. CPU/GPU계산은학교jobsubmit으로수행한다.

주장가능: '모델이실제로관측한빨간공경험을예측latent에서구별할수있는신호가특정horizon까지선형적으로판독됐다.'

주장불가: score.8=기억80%,실패=모든정보소실,경험label판독=물체전체내용보존,현재장면/위치/경로단서와무관한인과적기억임을확정.

현재상태:계획수정완료. 후보생성·검수·존재/경험Probe구현·학습은아직미실행.
