"""Paired comparison of fixed-cohort arm outputs, grouped by episode."""
import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np


def paired_summary(control,candidate):
    for key in ['episode','segment','horizon','source_step','object_id','target']:
        if not np.array_equal(control[key],candidate[key]):raise ValueError('Different evaluation cohort/order/targets: '+key)
    result={}
    for name,lo,hi in [('future_1_50',1,50),('late_20_50',20,50),('step50',50,50)]:
        mask=(control['horizon']>=lo)&(control['horizon']<=hi)
        if not mask.any():raise ValueError('Missing evaluation range')
        ids=np.unique(control['episode'][mask]);a=[];b=[]
        for episode in ids:
            m=mask&(control['episode']==episode)
            a.append(control['error'][m].mean());b.append(candidate['error'][m].mean())
        a=np.asarray(a);b=np.asarray(b);delta=b-a
        rng=np.random.default_rng(42)
        draws=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1)
        result[name]={'control_l2':float(a.mean()),'candidate_l2':float(b.mean()),
                      'candidate_minus_control':float(delta.mean()),
                      'bootstrap_95_ci':np.quantile(draws,[.025,.975]).tolist(),
                      'paired_episodes':len(ids),'interpretation':'negative difference favors candidate; exploratory single-seed comparison'}
    return result


def write_report(root,comparisons):
    read=lambda path: json.loads(path.read_text())
    arms=['control','a','b','c']
    summaries={a:read(root/a/'train/training_summary.json') for a in arms}
    if any(not x['completed'] or x['updates']!=10000 for x in summaries.values()):
        raise ValueError('Final report requires all arms to complete 10,000 updates')
    metrics={a:read(root/a/'probe/metrics.json') for a in arms}
    observed={a:read(root/a/'observed_diagnostic/metrics.json') for a in arms}
    selected={}
    for a in arms:
        rows=[json.loads(line) for line in (root/a/'train/training.jsonl').read_text().splitlines()]
        best=min((r for r in rows if 'validation_mse' in r and
                  r['validation_latent_std']>=summaries[a]['eligible_std_floor']),key=lambda r:r['validation_mse'])
        selected[a]=best['update']
    def average(a,lo,hi):
        return float(np.mean([metrics[a]['model'][str(h)]['mean_l2'] for h in range(lo,hi+1)]))
    table=['| 지표 | Control | A | B | C |','|---|---|---|---|---|']
    values=[('완료 추가 update',[10000]*4),('선택 checkpoint update',[selected[a] for a in arms]),
            ('1–50 평균 L2',[f'{average(a,1,50):.4f}' for a in arms]),
            ('20–50 평균 L2',[f'{average(a,20,50):.4f}' for a in arms]),
            ('50-step L2',[f'{average(a,50,50):.4f}' for a in arms]),
            ('관측 전용 Probe L2',[f"{observed[a]['test_mean_l2']:.4f}" for a in arms]),
            ('학습 루프 시간(초)',[f"{summaries[a]['elapsed_seconds']:.1f}" for a in arms]),
            ('Peak GPU allocated(GiB)',[f"{summaries[a]['peak_gpu_allocated_bytes']/1024**3:.3f}" for a in arms])]
    for name,items in values:table.append('| '+name+' | '+' | '.join(map(str,items))+' |')
    paired=['| 비교 | 1–50 L2 차이 | Episode bootstrap 95% 구간 |','|---|---|---|']
    interpretation=[]
    for a in ['a','b','c']:
        v=comparisons[a]['future_1_50'];lo,hi=v['bootstrap_95_ci']
        paired.append(f"| {a.upper()}−Control | {v['candidate_minus_control']:.4f} | [{lo:.4f}, {hi:.4f}] |")
        finding='관측된 평균 오차 감소' if v['candidate_minus_control']<0 else '관측된 평균 오차 증가'
        uncertainty='구간이 0을 포함해 방향의 불확실성이 남는다.' if lo<=0<=hi else '이 고정 cohort의 episode bootstrap 구간은 0을 포함하지 않는다.'
        interpretation.append(f"- {a.upper()}: {finding}({v['candidate_minus_control']:+.4f}). {uncertainty}")
    template=(Path(__file__).resolve().parents[1]/'docs/SPATIAL_DENSE_EXPERIMENT_REPORT.md').read_text()
    begin=template.index('\n\n')+2;end=template.index('## 0.')
    template=template[:begin]+f"실험 시작일: 2026-11-28. 보고서 생성: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat()}. **현재 상태: 네 군 10,000 추가 update·Probe·고정 평가 완료.**\n\n"+template[end:]
    start=template.index('### 본 비교');end=template.index('## 4.')
    section='### 본 비교\n\n'+'\n'.join(table)+'\n\n'+'\n'.join(paired)+"\n\n차이는 candidate−Control이며 음수가 개선이다. 단위는 grid cell의 상대 좌표 L2다. 시간은 학습 루프이며 데이터 준비·rollout·Probe 시간을 포함하지 않는다.\n\n![0–50-step 위치 오차](comparison.png)\n\n"
    template=template[:start]+section+template[end:]
    template=template.replace('현재 확인한 것은 **학습 경로·재개·추론 연결이 구현됐다는 것**이다. 기존 대비 위치 정확도 개선은 본 실험 전에는 판단할 수 없다.',
        '\n'.join(interpretation)+'\n\n위 구간은 고정 초기 가중치·단일 seed·고정 test cohort의 episode 변동을 나타낸다. 학습 seed 변동이나 인과적 기억 개선까지 입증하지 않는다.')
    template=template.replace('완료 후 다음 기준으로 해석한다.','추가 해석 기준은 다음과 같다.')
    start=template.index('## 5.');end=template.index('## 재실행',start)
    template=template[:start]+"## 5. 다음 단계\n\n1. 관측 전용 진단과 장기 오차를 함께 보고 이득의 위치를 구분한다.\n2. 효과가 있는 설정은 공통 추가 seed로 반복해 학습 변동을 확인한다.\n3. A가 악화하면 평균 pooling의 정보 손실을 검토한다. 학습형 pooling·네 장 Dense·계수 변경은 별도 실험으로 사전 정의한다.\n4. 기존 한계인 공유 맵·미래 가시성 휴리스틱·인과적 기억 미검증을 유지해 보고한다.\n\n"+template[end:]
    (root/'report.md').write_text(template)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    for a in arms:ax.plot(range(51),[metrics[a]['model'][str(h)]['mean_l2'] for h in range(51)],label=a.upper())
    ax.axvline(.5,color='grey',alpha=.5);ax.set(xlabel='Step (0 = observed; 1-50 = predicted)',ylabel='Position L2 (grid cells)')
    ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root
    arrays={}
    for arm in ['control','a','b','c']:
        with np.load(root/arm/'probe/predictions.npz',allow_pickle=False) as f:arrays[arm]={k:f[k] for k in f.files}
    results={arm:paired_summary(arrays['control'],arrays[arm]) for arm in ['a','b','c']}
    (root/'paired_comparison.json').write_text(json.dumps(results,indent=2))
    write_report(root,results)
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
