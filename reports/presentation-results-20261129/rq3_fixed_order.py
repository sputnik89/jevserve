"""RQ3: change retained capacity only; keep state-first prompts fixed."""
from pathlib import Path
import os, json, hashlib, zipfile
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/jevserve-presentation-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
BASE=Path(__file__).resolve().parent
OUT=BASE/'rq3-state-first'; OUT.mkdir(exist_ok=True)
raw=(BASE/'figure-data.json').read_bytes(); data=json.loads(raw)['sharing']
workloads=['public-eval','evolving-short','candidate-edits','long']
labels=['Public short','Evolving short','Candidate revisions','Real long pilot']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':13,
 'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
specs=[
 ('throughput','rps','Throughput versus retained capacity','Throughput relative to 4,096 slots',1.4,
  'Bars: ratios of five-replay medians. Small short-workload rate differences do not establish a capacity benefit.'),
 ('historical-reuse','reused','Historical reuse versus retained capacity','Reused tokens relative to 4,096 slots',1.95,
  'Counts per complete replay; identical across five replays. Long pilot: 307,200 → 498,465 reused tokens.'),
 ('memory','memory','GPU memory versus retained capacity','Peak allocated GPU memory (GiB)',13,
  'Maximum allocated peak over five replays. Long pilot: 8.698 → 10.395 GiB (+1.697 GiB).')]
for name,key,title,ylabel,top,foot in specs:
 fig,ax=plt.subplots(figsize=(11,6)); x=np.arange(4)
 for j,cap in enumerate(['4096','8192']):
  vals=[]
  for w in workloads:
   value=data[f'{w}|state-first|{cap}'][key]
   if key!='memory': value/=data[f'{w}|state-first|4096'][key]
   vals.append(value)
  pos=x+(j-.5)*.34
  ax.bar(pos,vals,width=.30,color=['#0072B2','#D55E00'][j],label=f'{int(cap):,} slots')
  for p,v in zip(pos,vals): ax.text(p,v+top*.018,f'{v:.3f}'+('×' if key!='memory' else ''),ha='center',fontsize=12)
 ax.set_xticks(x,labels); ax.set_ylim(0,top); ax.set_ylabel(ylabel)
 ax.grid(axis='y',color='#e2e2e2',linewidth=.7); ax.set_axisbelow(True)
 if key!='memory': ax.axhline(1,color='#777777',linestyle='--',linewidth=1)
 ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=12)
 fig.text(.07,.94,'RQ3 · '+title,fontsize=21,fontweight='bold')
 fig.text(.07,.885,'Fixed: state-first prompts + combined sharing     Varied: 4,096 vs. 8,192 retained slots',fontsize=12,color='#555555')
 fig.text(.07,.055,foot,fontsize=10)
 fig.tight_layout(rect=[.035,.13,.985,.84])
 for ext in ['png','svg','pdf']: fig.savefig(OUT/f'rq3-{name}.{ext}',dpi=180,facecolor='white')
 plt.close(fig)
(OUT/'provenance.json').write_text(json.dumps({'input':str(BASE/'figure-data.json'),
 'sha256':hashlib.sha256(raw).hexdigest(),'prompt_order':'state-first',
 'scope':'combined sharing; capacity comparison only','original_source_hashes':str(BASE/'provenance.json')},indent=2)+'\n')
with zipfile.ZipFile(OUT/'rq3-state-first.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(OUT.iterdir()):
  if p.suffix in ['.png','.pdf','.svg','.json']: z.write(p,p.name)
 z.write(__file__,'rq3_fixed_order.py')
 z.write(BASE/'figure-data.json','figure-data.json')
 z.write(BASE/'provenance.json','original-provenance.json')
print(OUT)
