"""Run and audit the original single-question short workloads in fresh workers."""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from run import launch, tune, sources, STRATEGIES
from verify_saved import audit
from jevbench.contract import write_json, read_json
from jevbench.workloads import load_workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workloads', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    names = ['public-eval', 'evolving-short', 'candidate-edits']
    manifests = {name: load_workload(args.workloads/name)[1] for name in ['public-dev', *names]}
    write_json(args.out/'inputs.json', manifests)
    print('Tuning microbatch sizes 1/2/4/8 on original public development only', flush=True)
    tune(SimpleNamespace(development=args.workloads/'public-dev', evaluation=args.workloads/'public-eval',
                         checkpoint=args.checkpoint, out=args.out/'tuning'))
    selection = read_json(args.out/'tuning/selection.json')
    size = selection['selected']['candidate_microbatch']
    print('Selected microbatch', size, flush=True)
    trials = [(name, order, strategy, cap) for name in names for order in ('state-first','question-first')
              for strategy,cap in [(STRATEGIES[0],0),(STRATEGIES[1],0),(STRATEGIES[2],0),
                                   (STRATEGIES[3],4096),(STRATEGIES[3],8192)]]
    random.Random(0).shuffle(trials)
    write_json(args.out/'plan.json', {'source_hashes':sources(), 'selection':selection,
                                    'trials':trials, 'warmup':1, 'repeats':5,
                                    'scope':'RQ1 within-request only; RQ2 combined vs within-request',
                                    'excluded':'64-token grid has multiple questions per request, outside this one-question comparison; no synthetic long workloads'})
    references = {}
    for name in names:
        for order in ('state-first','question-first'):
            cell = args.out/name/'reference'/order
            print('Reference', name, order, flush=True)
            if launch(args.workloads/name,args.checkpoint,cell,STRATEGIES[1],order,0,1,repeats=1,warmup=0):
                raise RuntimeError('Independent reference failed: '+str(cell))
            if read_json(cell/'summary.json')['gpu_uuid'] != selection['selected']['gpu_uuid']:
                raise ValueError('Tuning/reference GPU changed')
            references[name,order] = cell
    status = {'complete':False, 'total':len(trials), 'completed':[]}
    for index,(name,order,strategy,cap) in enumerate(trials):
        label = strategy+(f'-cache-{cap}' if cap else '')
        cell = args.out/name/label/order
        print(f'Experiment {index+1}/{len(trials)}: {name} {order} {label}', flush=True)
        code = launch(args.workloads/name,args.checkpoint,cell,strategy,order,cap,size)
        audit_path = cell.parent/(order+'-audit.json')
        audit(args.workloads/name,references[name,order],[cell],args.checkpoint,audit_path)
        report = read_json(audit_path)['workers'][str(cell)]
        status['completed'].append({'workload':name,'order':order,'strategy':strategy,'cache_tokens':cap,
                                    'path':str(cell),'exit_code':code,'audit':report})
        write_json(args.out/'status.json', status)
        if report['status'] not in ('accepted','oom'):
            raise RuntimeError('Experiment failed acceptance: '+str(cell))
    status['complete'] = True
    write_json(args.out/'status.json', status)
    print('All short-workload experiments completed and audited', flush=True)


if __name__ == '__main__':
    main()
