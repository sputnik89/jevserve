#!/usr/bin/env python3
"""Read-only independent audit of completed workers, with a separate audit output."""
import argparse,json
from pathlib import Path
from backend.contract import digest,model_input,validate_response,write_json
from backend.workloads.io import load_workload
from backend.runner import summarize
from backend.model.nanojev import pack_requests
from backend.model.ordering import prepare_ordered_examples
from backend.workloads.public import tokenizer_tools
from backend.attention.sharing import common_prefix
from benchmarks.sharing.runner import validate_trace,compare_records


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(workload, reference, candidates, checkpoint, out=None):
    rows,manifest=load_workload(workload)
    ref=json.loads((reference/'summary.json').read_text())
    require(ref['workload_sha256'] == manifest['requests_sha256'], 'Reference workload differs')
    require(digest(reference / 'replay-000.json') == ref['replay_sha256']['replay-000.json'],
            'Reference replay hash changed')
    reference_run = json.loads((reference / 'replay-000.json').read_text())
    require(reference_run['complete'], 'Incomplete reference')
    expected = reference_run['records']
    for row in rows:
        target = expected[row['id']]
        require(validate_response(row, target['response']) == target['decoded'], 'Invalid reference')
    require(ref['config']['strategy'] == 'full-path-microbatching' and
            ref['config']['candidate_microbatch'] == 1, 'Reference must score one candidate at a time')
    tokenizer, upstream, tokenizer_sha = tokenizer_tools(checkpoint)
    require(tokenizer_sha == ref['executor']['tokenizer_sha256'], 'Tokenizer changed')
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
        require(not (cell / 'failure.json').exists(), 'Conflicting failure and summary')
        for key in ('workload_sha256','gpu_uuid','source_hashes','packages'):
            require(s[key] == ref[key], 'Mismatched reference field: ' + key)
        for key in ('checkpoint_sha256','tokenizer_sha256','precision','prompt_order'):
            require(s['executor'][key] == ref['executor'][key], 'Model/reference mismatch: ' + key)
        require(set(s['replay_sha256']) == {f'replay-{i:03d}.json' for i in range(5)}, 'Missing measured replay')
        error=0.;disagreements=0;replays=[]
        for name,sha in s['replay_sha256'].items():
            require(digest(cell/name)==sha, "Audit failed: digest(cell/name)")
            r=json.loads((cell/name).read_text())
            require(r['complete'], 'Incomplete replay')
            replays.append(r)
            for row in rows:
                actual = r['records'][row['id']]
                require(validate_response(row, actual['response']) == actual['decoded'], 'Invalid prediction')
            delta,changed=compare_records(r['records'],expected);error=max(error,delta);disagreements+=changed
            traces=r['execution_diagnostics']['reads'];validate_trace(rows,traces,s['config'])
            previous=[];episode=None
            for row,trace in zip(rows,traces):
                data=tokens[row['id']];prefix=data['prefix'];paths=data['paths']
                if row['metadata']['episode_id']!=episode:previous=[]
                episode=row['metadata']['episode_id']
                cap=s['config']['cache_tokens']
                reuse=common_prefix(prefix,previous) if cap else 0
                require(trace['historical_reused_tokens']==reuse, "Audit failed: trace['historical_reused_tokens']")
                require(trace['prefix_tokens']==len(prefix), "Audit failed: trace['prefix_tokens']")
                require(trace['candidate_paths']==len(paths), "Audit failed: trace['candidate_paths']")
                require(trace['path_tokens']==sum(map(len,paths)), "Audit failed: trace['path_tokens']")
                require(trace['retained_tokens']==min(cap,len(prefix)), "Audit failed: trace['retained_tokens']")
                previous=prefix[:cap]
        recomputed=summarize(rows,replays)
        require(recomputed['metrics']==s['metrics'], "Audit failed: recomputed['metrics']")
        require(recomputed['accuracy_by_family']==s['accuracy_by_family'], "Audit failed: recomputed['accuracy_by_family']")
        accepted=error<=1e-5 and disagreements==0 and recomputed['validation']['repeat_decisions_stable']
        report['workers'][str(cell)]={'status':'accepted' if accepted else 'rejected','metrics':s['metrics'],
            'by_source':s['by_source'],'max_probability_error':error,'decoded_disagreements':disagreements,
            'summary_sha256':digest(cell/'summary.json'),'replays_audited':len(replays)}
    if out is None:
        return report
    write_json(out,report)
    print(json.dumps({k:{x:v[x] for x in ('status','metrics','max_probability_error') if x in v} for k,v in report['workers'].items()},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--workload',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--candidates',type=Path,nargs='+',required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise ValueError('Use a new audit output file')
    audit(a.workload,a.reference,a.candidates,a.checkpoint,a.out)

if __name__=='__main__':main()
