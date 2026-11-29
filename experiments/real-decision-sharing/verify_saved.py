#!/usr/bin/env python3
"""Read-only independent audit of completed workers, with a separate audit output."""
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1] / 'src'))
from jevbench.contract import digest,model_input,validate_response,write_json
from jevbench.workloads import load_workload
from jevbench.runner import summarize
from jevbench.nanojev import pack_requests
from jevbench.ordering import prepare_ordered_examples
from jevbench.gpu_workloads import tokenizer_tools
from jevbench.sharing import common_prefix
from run import validate_trace,compare_records


def audit(workload,reference,candidates,checkpoint,out):
    rows,manifest=load_workload(workload)
    ref=json.loads((reference/'summary.json').read_text())
    assert ref['workload_sha256']==manifest['requests_sha256']
    assert digest(reference/'replay-000.json')==ref['replay_sha256']['replay-000.json']
    expected=json.loads((reference/'replay-000.json').read_text())['records']
    for row in rows:assert validate_response(row,expected[row['id']]['response'])==expected[row['id']]['decoded']
    tokenizer,upstream,_=tokenizer_tools(checkpoint)
    tokens={}
    for row in rows:
        payload,_=pack_requests([model_input(row)])
        ex,=prepare_ordered_examples(payload,tokenizer,ref['executor']['max_length'],upstream,ref['executor']['prompt_order'])
        suffix=tokenizer.encode(f"Candidate:\n{ex['candidate_texts'][0]}\nDecision:",add_special_tokens=False)+[tokenizer.eos_token_id]
        tokens[row['id']]={'prefix':ex['leaf_tokens'][0][:-len(suffix)],'paths':ex['leaf_tokens']}
    report={'reference_sha256':digest(reference/'summary.json'),'workload_sha256':manifest['requests_sha256'],
            'prompt_order':ref['executor']['prompt_order'],'workers':{}}
    for cell in candidates:
        if not (cell/'summary.json').exists():
            report['workers'][str(cell)]=json.loads((cell/'failure.json').read_text()) if (cell/'failure.json').exists() else {'status':'incomplete'}
            continue
        s=json.loads((cell/'summary.json').read_text())
        for key in ('workload_sha256','gpu_uuid','source_hashes','packages'):assert s[key]==ref[key],key
        for key in ('checkpoint_sha256','tokenizer_sha256','precision','prompt_order'):assert s['executor'][key]==ref['executor'][key],key
        assert len(s['replay_sha256'])==5
        error=0.;disagreements=0;replays=[]
        for name,sha in s['replay_sha256'].items():
            assert digest(cell/name)==sha
            r=json.loads((cell/name).read_text());assert r['complete'];replays.append(r)
            for row in rows:assert validate_response(row,r['records'][row['id']]['response'])==r['records'][row['id']]['decoded']
            delta,changed=compare_records(r['records'],expected);error=max(error,delta);disagreements+=changed
            traces=r['execution_diagnostics']['reads'];validate_trace(rows,traces,s['config'])
            previous=[];episode=None
            for row,trace in zip(rows,traces):
                data=tokens[row['id']];prefix=data['prefix'];paths=data['paths']
                if row['metadata']['episode_id']!=episode:previous=[]
                episode=row['metadata']['episode_id']
                cap=s['config']['cache_tokens']
                reuse=common_prefix(prefix,previous) if cap else 0
                assert trace['historical_reused_tokens']==reuse
                assert trace['prefix_tokens']==len(prefix)
                assert trace['candidate_paths']==len(paths)
                assert trace['path_tokens']==sum(map(len,paths))
                assert trace['retained_tokens']==min(cap,len(prefix))
                previous=prefix[:cap]
        recomputed=summarize(rows,replays)
        assert recomputed['metrics']==s['metrics']
        assert recomputed['accuracy_by_family']==s['accuracy_by_family']
        accepted=error<=1e-5 and disagreements==0 and recomputed['validation']['repeat_decisions_stable']
        report['workers'][str(cell)]={'status':'accepted' if accepted else 'rejected','metrics':s['metrics'],
            'by_source':s['by_source'],'max_probability_error':error,'decoded_disagreements':disagreements,
            'summary_sha256':digest(cell/'summary.json'),'replays_audited':len(replays)}
    write_json(out,report)
    print(json.dumps({k:{x:v[x] for x in ('status','metrics','max_probability_error') if x in v} for k,v in report['workers'].items()},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--workload',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--candidates',type=Path,nargs='+',required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise ValueError('Use a new audit output file')
    audit(a.workload,a.reference,a.candidates,a.checkpoint,a.out)

if __name__=='__main__':main()
