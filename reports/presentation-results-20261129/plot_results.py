"""Generate presentation figures from accepted audits; never modify run evidence."""
from pathlib import Path
import hashlib, json, os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/jevserve-presentation-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCES = {}
MISSING = []
def read(p):
    p = Path(p)
    if not p.is_absolute(): p = ROOT / p
    raw = p.read_bytes()
    SOURCES[str(p.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

data = {}
for workload in ['public-eval', 'evolving-short', 'candidate-edits', 'long']:
    for order in ['state-first', 'question-first']:
        if workload != 'long':
            files = [ROOT / f'reports/short-decision-sharing/{workload}-{order}-audit.json']
        elif order == 'state-first':
            files = [ROOT / 'reports/real-decision-sharing/state-first-independent-audit.json']
        else:
            files = sorted((ROOT / 'reports/real-decision-sharing').glob('question-first-*-audit.json'))
        for f in files:
            audit = read(f)
            for path, worker in audit.get('workers', {}).items():
                if 'full-path-batching' in path: method = 'full'
                elif 'microbatch' in path: method = 'micro'
                elif '4096' in path: method = '4096'
                elif '8192' in path: method = '8192'
                elif 'within-request' in path: method = 'within'
                else: continue
                key = (workload, order, method)
                if worker['status'] != 'accepted':
                    data[key] = {'status': worker['status']}
                    continue
                d = Path(path)
                if not d.is_absolute(): d = ROOT / d
                summary = read(d / 'summary.json')
                assert SOURCES[str((d/'summary.json').relative_to(ROOT))] == worker['summary_sha256']
                replays = []
                for p in sorted(d.glob('replay-*.json')):
                    replay = read(p)
                    if p.name in summary.get('replay_sha256', {}):
                        assert SOURCES[str(p.relative_to(ROOT))] == summary['replay_sha256'][p.name]
                    replays.append(replay)
                assert len(replays) == 5 and all(r['complete'] for r in replays)
                diag = replays[0]['execution_diagnostics']['reads']
                data[key] = dict(status='accepted', rps=worker['metrics']['request_throughput_rps'],
                    memory=worker['metrics']['peak_allocated_gpu_gib'],
                    accuracy=worker['metrics']['request_accuracy'],
                    samples=[r['request_throughput_rps'] for r in replays],
                    reused=sum(r['historical_reused_tokens'] for r in diag),
                    computed=sum(r['computed_tokens'] for r in diag))

sched_path = 'reports/adaptive-scheduling/20261129-benchmark-performance-01/chunk-10/metrics.json'
sched = read(sched_path)
sc = {(c['workload'], c['budget'], c['policy']): c for c in sched['conditions']}
MISSING = [c['id'] for c in sched['conditions'] if c['status'] != 'accepted']
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':12, 'axes.titlesize':15,
    'axes.labelsize':12, 'axes.spines.top':False, 'axes.spines.right':False,
    'svg.fonttype':'none', 'pdf.fonttype':42, 'savefig.facecolor':'white'})
BLUE, ORANGE, GREEN, GRAY = '#0072B2', '#D55E00', '#009E73', '#666666'
workloads = ['public-eval', 'evolving-short', 'candidate-edits', 'long']
labels = ['Public short\n128 requests', 'Evolving short\n60 requests', 'Candidate revisions\n12 requests', 'Real long pilot\n100 requests']
captions = {}
def finish(fig, name, title, footer):
    fig.suptitle(title, x=.04, ha='left', fontsize=19, fontweight='bold')
    fig.text(.04, .025, footer, fontsize=10, va='bottom', linespacing=1.5)
    fig.tight_layout(rect=[.02,.15,.99,.90], w_pad=3)
    for ext in ['png','svg','pdf']:
        fig.savefig(OUT/f'{name}.{ext}', dpi=180)
    captions[name] = {'title':title, 'caption':footer}
    plt.close(fig)
def clean(ax, axis='y'):
    ax.grid(axis=axis, color='#dddddd', linewidth=.6)
    ax.set_axisbelow(True)
def get(w,m,o='state-first'): return data[(w,o,m)]

# RQ1: absolute throughput panels prevent an unlabelled change of baseline.
fig, axs = plt.subplots(1,4,figsize=(14,5.6))
for ax,w,label in zip(axs, workloads, labels):
    methods=['full','micro','within']
    for i,m in enumerate(methods):
        d=get(w,m)
        if d['status'] != 'accepted':
            ax.text(i,.035,'OOM',ha='center',transform=ax.get_xaxis_transform(),color=ORANGE,fontweight='bold')
            continue
        v=d['rps']; lo,hi=min(d['samples']),max(d['samples'])
        ax.bar(i,v,color=[GRAY,BLUE,GREEN][i],width=.64)
        ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],color='black',capsize=4,fmt='none')
        ax.text(i,v*1.04,f'{v:.3f}' if w=='long' else f'{v:.1f}',ha='center',fontsize=11)
    ax.set_xticks(range(3),['Full\nbatch','Micro-\nbatch','Within\nrequest']); ax.set_xlim(-.6,2.6)
    ax.set_title(label); ax.set_ylim(0,max(get(w,m).get('rps',0) for m in methods)*1.22)
    ax.set_ylabel('Throughput (requests/s) ↑'); clean(ax)
finish(fig,'rq1-within-request','RQ1 · Within-request sharing helps the long pilot, but slows short workloads',
 'State-first; no historical sharing. Bars: median of five replay rates; whiskers: replay min–max. Panel scales differ.\nLong full batching: OOM. Boolean questions use one path and have no within-request candidate-prefix saving.')

# RQ2: normalize every workload to its own within-request median.
fig,ax=plt.subplots(figsize=(12.5,5.5)); x=np.arange(4)
for j,m in enumerate(['within','4096','8192']):
    vals=[]; lows=[]; highs=[]
    for w in workloads:
        d=get(w,m); base=get(w,'within')['rps']; v=d['rps']/base
        vals.append(v); lows.append(v-min(d['samples'])/base); highs.append(max(d['samples'])/base-v)
    pos=x+(j-1)*.23
    ax.bar(pos,vals,.21,color=[GRAY,BLUE,GREEN][j],label=['Within only','Combined · 4,096 slots','Combined · 8,192 slots'][j])
    ax.errorbar(pos,vals,yerr=[lows,highs],fmt='none',color='black',capsize=3)
    for px,v in zip(pos,vals): ax.text(px,v+.04,f'{v:.2f}×',ha='center',fontsize=11)
ax.axhline(1,color='black',linestyle='--',linewidth=1); ax.set_ylim(0,1.85)
ax.set_xticks(x,labels); ax.set_ylabel('Throughput / within-request median ↑'); clean(ax)
ax.legend(ncol=3,loc='upper left',frameon=False,fontsize=11)
finish(fig,'rq2-historical-reuse','RQ2 · Historical reuse helps related decisions, but slows public short requests',
 'State-first. Bars: replay-median throughput divided by the same workload’s within-only median.\nWhiskers: numerator replay min–max with that fixed denominator; not a confidence interval for speedup.')

# RQ3: short saturation and long throughput/memory tradeoff.
fig,axs=plt.subplots(1,2,figsize=(13,5.7))
ax=axs[0]
for j,o in enumerate(['state-first','question-first']):
    vals=[get(w,'8192',o)['rps']/get(w,'4096',o)['rps'] for w in workloads[:3]]
    pos=np.arange(3)+(j-.5)*.3
    ax.scatter(pos,vals,color=[BLUE,ORANGE][j],marker=['o','s'][j],s=65,label=o)
    for px,v in zip(pos,vals): ax.annotate(f'{v:.3f}×',(px,v),xytext=(0,9 if j==0 else -18),textcoords='offset points',ha='center',fontsize=10)
ax.axhline(1,color=GRAY,linestyle='--'); ax.set_ylim(.9,1.1)
ax.set_xticks(range(3),['Public','Evolving','Revisions']); ax.set_ylabel('Throughput ratio: 8,192 / 4,096 ↑')
ax.set_title('Short: identical reuse and allocated peak'); ax.legend(frameon=False,fontsize=10,loc='upper right'); clean(ax)
ax=axs[1]
for o,c,marker,style in [('state-first',BLUE,'o','-'),('question-first',ORANGE,'s','--')]:
    ds=[get('long',m,o) for m in ['4096','8192']]
    ax.plot([d['memory'] for d in ds],[d['rps'] for d in ds],color=c,marker=marker,linestyle=style,label=o)
    for m,d in zip(['4,096','8,192'],ds):
        v=d['rps']; ax.errorbar(d['memory'],v,yerr=[[v-min(d['samples'])],[max(d['samples'])-v]],fmt='none',color=c,capsize=3)
    offset= -19 if o=='state-first' else 12
    for m,d in zip(['4,096','8,192'],ds): ax.annotate(f'{m} slots · {d["rps"]:.3f}',(d['memory'],d['rps']),xytext=(0,offset),textcoords='offset points',ha='center',fontsize=10)
ax.set_xlim(8.15,10.95); ax.set_ylim(.30,.44); ax.set_title('Long: more reuse costs more memory')
ax.set_xlabel('Peak allocated GPU memory (GiB) →'); ax.set_ylabel('Throughput (requests/s) ↑'); ax.legend(frameon=False,fontsize=10); clean(ax)
finish(fig,'rq3-history-capacity','RQ3 · Larger retention helps only when it preserves additional usable history',
 'Combined sharing. Short limits retain identical history; rate differences alone do not establish a capacity benefit.\nLong: +17.6–20.5% throughput; 8.698 → 10.395 GiB peak memory. Whiskers: five-replay min–max.')

# RQ4: order is a semantic change, even when accuracy is unchanged.
fig,axs=plt.subplots(1,2,figsize=(13.5,5.8))
ax=axs[0]
for j,m in enumerate(['within','8192']):
    vals=[get(w,m,'question-first')['rps']/get(w,m)['rps'] for w in workloads]
    pos=np.arange(4)+(j-.5)*.26
    ax.scatter(pos,vals,s=60,color=[BLUE,ORANGE][j],marker=['o','s'][j],label=['Within only','Combined · 8,192'][j])
    for px,v in zip(pos,vals): ax.annotate(f'{v:.3f}×',(px,v),xytext=(0,10 if j==0 else -18),textcoords='offset points',ha='center',fontsize=9)
ax.axhline(1,color=GRAY,linestyle='--'); ax.set_ylim(.94,1.07); ax.set_xticks(range(4),['Public','Evolving','Revisions','Long'])
ax.set_title('Throughput changes are small and inconsistent'); ax.set_ylabel('Question-first / state-first throughput'); ax.legend(frameon=False,fontsize=10,loc='upper left'); clean(ax)
ax=axs[1]; changed=[8,0,0,13]; totals=[128,60,12,100]
ax.bar(range(4),[100*a/b for a,b in zip(changed,totals)],color=BLUE,width=.6)
for i,(a,b) in enumerate(zip(changed,totals)): ax.text(i,100*a/b+.6,f'{a}/{b}',ha='center')
ax.set_xticks(range(4),['Public','Evolving','Revisions','Long']); ax.set_ylim(0,17)
ax.set_ylabel('Decisions changed by prompt order (%)'); ax.set_title('The same requests can receive different decisions'); clean(ax)
for p in ['reports/short-decision-sharing/README.md','reports/real-decision-sharing/prompt-order-comparison-final.json']:
    path=ROOT/p; SOURCES[p]=hashlib.sha256(path.read_bytes()).hexdigest()
finish(fig,'rq4-prompt-order','RQ4 · Prompt order changes decisions without a consistent speed advantage',
 'Rates are ratios of five-replay medians, descriptive only. Public accuracy: 46.88% → 45.31%; long accuracy: 40% → 40%.\nExecution methods agree at a fixed order. Equal aggregate accuracy across orders does not imply equal decisions.')

# Scheduler: medians plus the observed range across paired seeds.
policies=['fifo','sjf','adaptive','cache-first']; colors=[GRAY,BLUE,ORANGE,GREEN]; markers=['o','s','D','^']
names={'fifo':'FIFO','sjf':'Shortest service','adaptive':'Adaptive','cache-first':'Cache-first'}
fig,axs=plt.subplots(1,2,figsize=(13.5,5.8))
for ax,w in zip(axs,['long','mixed']):
    for p,c,m in zip(policies,colors,markers):
        cell=sc[(w,'moderate',p)]
        if cell['status']!='accepted': continue
        d=cell['metrics']; v=d['throughput_rps']; y=d['overall']['latency_seconds']['p95']
        xs=[s['metrics']['throughput_rps'] for s in cell['paired_samples']]
        ys=[s['metrics']['overall']['latency_seconds']['p95'] for s in cell['paired_samples']]
        ax.errorbar(v,y,xerr=[[v-min(xs)],[max(xs)-v]],yerr=[[y-min(ys)],[max(ys)-y]],fmt=m,color=c,capsize=4,markersize=8)
        ax.annotate(names[p],(v,y),xytext=(8,8),textcoords='offset points',fontsize=11)
    ax.set_title('Long requests' if w=='long' else 'Mixed short + long requests')
    ax.set_xlabel('Throughput (requests/s) →'); ax.set_ylabel('p95 request latency (s) ↓'); clean(ax)
    ax.set_ylim(0,190); ax.set_xlim((.29,.42) if w=='long' else (.67,.93))
finish(fig,'scheduler-policy','Scheduler · Throughput gains come with higher tail latency',
 'PROVISIONAL: chunk-10, 22/28 conditions accepted. Moderate history budget (2 GiB); cache-first missing in both panels.\nPoints: median of five seeded replays; whiskers: seed min–max. Fixed combined backend, 16 active sessions; lower-right is better.')

fig,axs=plt.subplots(1,2,figsize=(13.5,5.8))
for p,c,m in zip(policies,colors,markers):
    through=[]; reuse=[]
    for b in ['tight','moderate','generous']:
        cell=sc[('mixed',b,p)]
        if cell['status']!='accepted': through.append(np.nan); reuse.append(np.nan); continue
        through.append(cell['metrics']['throughput_rps']); reuse.append(cell['metrics']['historical_tokens_reused']/1000)
    for ax,ys in zip(axs,[reuse,through]):
        ax.plot([.5,2,4],ys,marker=m,color=c,label=names[p],linestyle='--' if p=='cache-first' else '-',markersize=7)
for ax in axs:
    ax.set_xticks([.5,2,4],['0.5\nTight','2\nModerate','4\nGenerous']); ax.set_xlabel('Global history budget (GiB)'); clean(ax)
axs[0].set_ylabel('Historical tokens reused / replay (thousands) ↑'); axs[0].set_ylim(-20,560)
axs[0].set_title('Policy determines how much history is reused'); axs[0].legend(frameon=False,fontsize=10)
axs[1].set_ylabel('Throughput (requests/s) ↑'); axs[1].set_ylim(.63,.93); axs[1].set_title('Extra budget benefits policies differently')
finish(fig,'scheduler-cache-pressure','Scheduler · History capacity and scheduling order must be evaluated together',
 'PROVISIONAL: mixed workload, chunk-10. Points: medians of five seeded replays; descriptive trends, no confidence intervals.\nCache-first at 2 GiB is missing (gap). All policies reuse zero historical tokens at 0.5 GiB; zero evictions does not imply low pressure.')

(OUT/'figure-data.json').write_text(json.dumps({'sharing':{'|'.join(k):v for k,v in data.items()},'scheduler_source':sched_path,'captions':captions},indent=2)+'\n')
(OUT/'provenance.json').write_text(json.dumps({'sources_sha256':SOURCES,'scheduler_complete':sched['complete'],'missing_scheduler_conditions':MISSING,'missing_sharing_artifacts':[], 'note':'Audited source snapshot; original manifests and evidence unmodified. Ratios are descriptive, not significance claims.'},indent=2)+'\n')
print(f'Generated {len(captions)} figures in PNG, SVG, PDF; {len(SOURCES)} hashed source files.')
