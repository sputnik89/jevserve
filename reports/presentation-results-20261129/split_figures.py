"""Single-metric replacements for RQ3/RQ4, using the same evidence snapshot."""
from pathlib import Path
import hashlib, json, os, zipfile
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/jevserve-presentation-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / 'separate-metrics'
OUT.mkdir(exist_ok=True)
raw = (BASE/'figure-data.json').read_bytes()
DATA = json.loads(raw)['sharing']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelsize':14,
    'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
BLUE, ORANGE = '#0072B2', '#D55E00'
WORKLOADS = ['public-eval','evolving-short','candidate-edits','long']
LABELS = ['Public short','Evolving short','Candidate revisions','Real long pilot']
CAPTIONS = {}
def d(w,m,o='state-first'): return DATA[f'{w}|{o}|{m}']
def canvas():
    fig,ax=plt.subplots(figsize=(11,6))
    ax.grid(axis='y',color='#e2e2e2',linewidth=.7); ax.set_axisbelow(True)
    return fig,ax
def finish(fig,name,title,subtitle,foot):
    fig.text(.07,.94,title,fontsize=21,fontweight='bold',ha='left')
    fig.text(.07,.885,subtitle,fontsize=12,color='#555555',ha='left')
    fig.text(.07,.035,foot,fontsize=10,ha='left',linespacing=1.5)
    fig.tight_layout(rect=[.035,.13,.985,.84])
    for ext in ['png','svg','pdf']: fig.savefig(OUT/f'{name}.{ext}',dpi=180,facecolor='white')
    CAPTIONS[name]={'title':title,'subtitle':subtitle,'footnote':foot}
    plt.close(fig)

# RQ3 throughput only: one metric, the same normalization in every workload.
fig,ax=canvas(); x=np.arange(4)
for j,o in enumerate(['state-first','question-first']):
    vals=[d(w,'8192',o)['rps']/d(w,'4096',o)['rps'] for w in WORKLOADS]
    pos=x+(j-.5)*.24
    ax.scatter(pos,vals,s=90,marker=['o','s'][j],color=[BLUE,ORANGE][j],label=o,zorder=3)
    for p,v in zip(pos,vals): ax.annotate(f'{v:.3f}×',(p,v),xytext=(0,13 if j==0 else -23),textcoords='offset points',ha='center',fontsize=12)
ax.axhline(1,color='#666666',linestyle='--',linewidth=1)
ax.set_xticks(x,LABELS); ax.set_xlim(-.5,3.5); ax.set_ylim(.90,1.30)
ax.set_ylabel('Throughput ratio: 8,192 / 4,096 slots')
ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=12)
finish(fig,'rq3-throughput','RQ3 · Throughput benefit of larger history',
 'Combined sharing · 8,192 versus 4,096 retained token slots',
 'Above 1× means faster at 8,192 slots. Values are ratios of five-replay medians; no confidence intervals.\nShort workloads retain identical history at both limits; their small rate differences do not establish a capacity benefit.')

# RQ3 memory only, with no speed metric or second axis.
fig,ax=canvas()
for j,m in enumerate(['4096','8192']):
    vals=[d(w,m)['memory'] for w in WORKLOADS]; pos=x+(j-.5)*.34
    ax.bar(pos,vals,width=.30,color=[BLUE,ORANGE][j],label=f'{int(m):,} slots')
    for p,v in zip(pos,vals): ax.text(p,v+.22,f'{v:.3f}',ha='center',fontsize=12)
ax.set_xticks(x,LABELS); ax.set_ylim(0,13); ax.set_ylabel('Peak allocated GPU memory (GiB)')
ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=12)
finish(fig,'rq3-memory','RQ3 · Memory cost of larger history',
 'Combined sharing · state-first prompts',
 'Maximum allocated peak over five measured replays. Both limits retain every eligible short prefix.\nOn the long pilot, increasing retention adds 1.697 GiB to peak allocated memory.')

# RQ4 throughput only.
fig,ax=canvas()
for j,m in enumerate(['within','8192']):
    vals=[d(w,m,'question-first')['rps']/d(w,m)['rps'] for w in WORKLOADS]; pos=x+(j-.5)*.24
    ax.scatter(pos,vals,s=90,marker=['o','s'][j],color=[BLUE,ORANGE][j],label=['Within-request only','Combined · 8,192 slots'][j],zorder=3)
    for p,v in zip(pos,vals): ax.annotate(f'{v:.3f}×',(p,v),xytext=(0,13 if j==0 else -23),textcoords='offset points',ha='center',fontsize=12)
ax.axhline(1,color='#666666',linestyle='--',linewidth=1)
ax.set_xticks(x,LABELS); ax.set_xlim(-.5,3.5); ax.set_ylim(.94,1.07)
ax.set_ylabel('Throughput ratio: question-first / state-first')
ax.legend(frameon=False,loc='upper left',fontsize=12)
finish(fig,'rq4-throughput','RQ4 · Prompt order and throughput',
 'Matched execution methods · question-first versus state-first',
 'Above 1× favors question-first; below 1× favors state-first.\nRatios of five-replay medians, descriptive only. The shown conditions have no consistent speed advantage.')

# RQ4 changed decisions only.
fig,ax=canvas(); changed=[8,0,0,13]; totals=[128,60,12,100]
vals=[100*a/b for a,b in zip(changed,totals)]
ax.bar(x,vals,width=.55,color=BLUE)
for p,v,a,b in zip(x,vals,changed,totals): ax.text(p,v+.55,f'{a}/{b} requests\n({v:.2f}%)',ha='center',fontsize=12)
ax.set_xticks(x,LABELS); ax.set_ylim(0,18); ax.set_ylabel('Requests with a changed decision (%)')
finish(fig,'rq4-decisions','RQ4 · Prompt order changes decisions',
 'Same requests and model · state-first versus question-first',
 'Counts compare decoded decisions between prompt orders. Controlled short workloads keep their decisions.\nWithin a fixed prompt order, all accepted execution methods agree with their independent reference.')

# RQ4 accuracy only: make unchanged aggregate accuracy visible separately.
fig,ax=canvas()
for j,o in enumerate(['state-first','question-first']):
    vals=[100*d(w,'within',o)['accuracy'] for w in WORKLOADS]; pos=x+(j-.5)*.34
    ax.bar(pos,vals,width=.30,color=[BLUE,ORANGE][j],label=o)
    for p,v in zip(pos,vals): ax.text(p,v+1.4,f'{v:.2f}%',ha='center',fontsize=11)
ax.set_xticks(x,LABELS); ax.set_ylim(0,118); ax.set_yticks(range(0,101,20)); ax.set_ylabel('Accuracy (%)')
ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=12)
finish(fig,'rq4-accuracy','RQ4 · Prompt order and aggregate accuracy',
 'All accepted execution methods have the same accuracy at a fixed prompt order',
 'Accuracy over unique requests, not repeated timing samples; workload sizes are 128, 60, 12, and 100.\nThe long pilot remains at 40% accuracy even though 13/100 individual decisions change.')

(OUT/'captions.json').write_text(json.dumps(CAPTIONS,indent=2)+'\n')
(OUT/'provenance.json').write_text(json.dumps({'input':str(BASE/'figure-data.json'),
    'input_sha256':hashlib.sha256(raw).hexdigest(),
    'original_source_hashes':str(BASE/'provenance.json'),
    'note':'Same frozen evidence as the first figures; no measurements or original files altered.'},indent=2)+'\n')
(OUT/'slide-text.txt').write_text('''RQ3 — separate figures
1. Throughput: the long pilot gains 17.6–20.5% at 8,192 slots. Short workloads gain no additional reuse.
2. Memory: long-pilot peak allocation increases from 8.698 to 10.395 GiB. Short-workload peaks are unchanged.
Takeaway: More retention helps when it preserves additional reusable history, at a measurable memory cost.

RQ4 — separate figures
1. Throughput: no consistent speed advantage from changing prompt order in the shown conditions.
2. Changed decisions: 8/128 public and 13/100 long decisions change; controlled short decisions do not.
3. Accuracy: public accuracy changes from 46.88% to 45.31%; long accuracy stays at 40%.
Takeaway: Prompt order changes model behavior; equal aggregate accuracy does not establish equal decisions.

Use one metric per chart. Each PNG has matching SVG and PDF exports. Throughput ratios are descriptive ratios of five-replay medians, not significance claims.
''')
with zipfile.ZipFile(OUT/'rq3-rq4-separate-metrics.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        if p.suffix in ['.png','.svg','.pdf','.txt','.json']: z.write(p,p.name)
    z.write(__file__,'split_figures.py')
    z.write(BASE/'figure-data.json','source-figure-data.json')
    z.write(BASE/'provenance.json','original-provenance.json')
print('Created five single-metric charts and a downloadable bundle:',OUT)
