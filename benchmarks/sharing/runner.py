#!/usr/bin/env python3
"""Fresh-process execution and strict analysis for the short and long decision sharing studies."""
import argparse
import importlib.metadata
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from benchmarks.common.provenance import sharing_sources
from backend.contract import digest, model_input, validate_response, read_json, write_json
from backend.workloads.io import load_workload
from backend.workloads.evolving import validate_episodes
from backend.runner import accuracy, summarize
from backend.execution import DecisionExecutor, STRATEGIES


def validate_trace(rows, traces, config):
    if len(rows) != len(traces):
        raise ValueError('Incomplete execution traces')
    previous = None
    episode = None
    previous_retained = 0
    shared = config['strategy'] in STRATEGIES[2:]
    for row, trace in zip(rows, traces):
        current = row['metadata']['episode_id']
        if episode != current:
            previous = None
            previous_retained = 0
        episode = current
        if trace['request_id'] != row['id'] or trace['strategy'] != config['strategy']:
            raise ValueError('Trace identity mismatch')
        reuse = trace['historical_reused_tokens']
        if reuse and (not config.get('cache_tokens') or previous != trace['historical_source_request']):
            raise ValueError('Nonhistorical prefix source')
        if reuse < 0 or reuse > min(previous_retained, trace['prefix_tokens']):
            raise ValueError('Invalid historical token count')
        if bool(reuse) != (trace['historical_source_request'] is not None):
            raise ValueError('Source must be present exactly when history is reused')
        if not previous and reuse:
            raise ValueError('Cold request reused history')
        if trace['retained_tokens'] > config.get('cache_tokens',0):
            raise ValueError('Retention capacity exceeded')
        avoided=(trace['candidate_paths']-1)*trace['prefix_tokens'] if shared else 0
        if trace['within_request_tokens_avoided'] != avoided or trace['path_tokens'] != trace['computed_tokens']+reuse+avoided:
            raise ValueError('Token accounting does not conserve logical work')
        previous=row['id']
        previous_retained=trace['retained_tokens']


def replay(rows, executor, monitor, config):
    executor.clear_request_cache();executor.reset_execution_diagnostics()
    monitor.start()
    observations=[];outputs=[];active=None
    started=time.perf_counter()
    try:
        for row in rows:
            t=time.perf_counter()
            episode=row['metadata']['episode_id']
            cold=episode!=active
            if cold:executor.clear_request_cache()
            active=episode
            output=executor.predict_batch([model_input(row)])
            observations.append({'request_id':row['id'],'family':row['family'],'cold':cold,
                                 'elapsed_seconds':time.perf_counter()-t})
            outputs.append(output[row['id']])
        t=time.perf_counter();executor.clear_request_cache();monitor.synchronize()
        observations[-1]['elapsed_seconds']+=time.perf_counter()-t
        elapsed=time.perf_counter()-started
        memory=monitor.read()
    except BaseException:
        executor.clear_request_cache()
        raise
    records={row['id']:{'response':output,'decoded':validate_response(row,output),'error':None}
             for row,output in zip(rows,outputs)}
    traces=executor.execution_diagnostics()['reads']
    validate_trace(rows,traces,config)
    return {'elapsed_seconds':elapsed,'request_throughput_rps':len(rows)/elapsed,
            'attempted_requests':len(rows),'completed_requests':len(rows),'complete':True,
            'replay_error':None,'memory':memory,'records':records,'requests':observations,
            'execution_diagnostics':{'reads':traces}}


def worker(args, study):
    from backend.utils.memory import CudaMonitor, MemoryLedger
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    monitor=None
    try:
        rows,manifest=load_workload(Path(args.workload));validate_episodes(rows)
        if study == 'long' and any(row['states'][0]['questions'][0]['kind'] != 'choice' for row in rows):
            raise ValueError('The long pilot requires choice questions')
        config=read_json(args.config)
        monitor=CudaMonitor(args.device)
        executor=DecisionExecutor(config,MemoryLedger())
        identity={'config':config,'source_hashes':sharing_sources(study),'workload_sha256':manifest['requests_sha256'],
                  'executor':executor.metadata(),'hardware':monitor.metadata(),
                  'gpu_uuid':str(monitor.properties.uuid),
                  'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata.get('Name')}}
        write_json(out/'run.json',identity)
        for _ in range(args.warmup):replay(rows,executor,monitor,config)
        replays=[]
        for i in range(args.repeats):
            result=replay(rows,executor,monitor,config)
            write_json(out/f'replay-{i:03d}.json',result);replays.append(result)
        summary=summarize(rows,replays)
        summary.update(identity)
        summary['replay_sha256']={f'replay-{i:03d}.json':digest(out/f'replay-{i:03d}.json') for i in range(args.repeats)}
        summary['by_source']={}
        for family in sorted({r['family'] for r in rows}):
            subset=[r for r in rows if r['family']==family]
            rates=[len(subset)/sum(o['elapsed_seconds'] for o in r['requests'] if o['family']==family) for r in replays]
            summary['by_source'][family]={**accuracy(subset,replays[0]['records']),
                                          'request_throughput_rps':statistics.median(rates)}
        summary['phase_mean_latency_seconds']={}
        for cold in (True,False):
            values=[statistics.mean(o['elapsed_seconds'] for o in r['requests'] if o['cold']==cold) for r in replays
                    if any(o['cold']==cold for o in r['requests'])]
            summary['phase_mean_latency_seconds']['cold' if cold else 'followup']=statistics.median(values) if values else None
        summary['source_timing_scope']='Per-request wall time including boundary reset and final cleanup; whole-replay overhead remains in aggregate throughput.'
        write_json(out/'summary.json',summary)
        return 0
    except Exception as exc:
        write_json(out/'failure.json',{'error':f'{type(exc).__name__}: {exc}',
                                     'status':'oom' if 'out of memory' in str(exc).lower() else 'failed'})
        raise
    finally:
        if monitor:monitor.close()


def launch(study, workload, checkpoint, out, strategy, order, cache, microbatch, repeats=5, warmup=1):
    config={'checkpoint_dir':str(Path(checkpoint).resolve()),'precision':'fp32','seed':0,
            'batch_questions':1,'memory_components':False,'strategy':strategy,'prompt_order':order,
            'cache_tokens':cache,'candidate_microbatch':microbatch}
    config_path=out.parent/(out.name+'.config.json');config_path.parent.mkdir(parents=True,exist_ok=True)
    write_json(config_path,config)
    cmd=[sys.executable,'-m', f'benchmarks.sharing.{study}.run','worker','--workload',str(Path(workload).resolve()),
         '--out',str(out.resolve()),'--config',str(config_path.resolve()),'--warmup',str(warmup),'--repeats',str(repeats)]
    with out.parent.joinpath(out.name+'.log').open('w') as log:
        code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
    write_json(out.parent/(out.name+'.receipt.json'),{'command':cmd,'exit_code':code,'slurm_job_id':os.getenv('SLURM_JOB_ID')})
    return code


def trajectory_keys(study, rows):
    if study == 'short':
        return {(row['family'], row['metadata']['source_id']) for row in rows}
    keys=set()
    for row in rows:
        p=row['metadata']['source_provenance']
        keys.add(tuple(p[k] for k in ('dataset_id','dataset_revision','source_config','raw_split','trajectory_id')))
    return keys



def compare_records(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError('Reference request IDs differ')
    error, disagreements = 0., 0
    for rid, target in expected.items():
        row = actual[rid]
        disagreements += row['decoded'] != target['decoded']
        if row['response'].keys() != target['response'].keys():
            raise ValueError('Reference state IDs differ')
        for sid, questions in target['response'].items():
            if row['response'][sid].keys() != questions.keys():
                raise ValueError('Reference question IDs differ')
            for qid, probabilities in questions.items():
                scores = row['response'][sid][qid]
                if scores.keys() != probabilities.keys():
                    raise ValueError('Reference candidate IDs differ')
                for cid, value in probabilities.items():
                    if not math.isfinite(scores[cid]) or not math.isfinite(value):
                        raise ValueError('Nonfinite probability')
                    error = max(error, abs(scores[cid] - value))
    return error, disagreements


def tune(args, study):
    dev,dev_manifest=load_workload(Path(args.development));evaluation,eval_manifest=load_workload(Path(args.evaluation))
    if trajectory_keys(study, dev)&trajectory_keys(study, evaluation):raise ValueError('Development/evaluation trajectories overlap')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    entries=[]
    for size in (1,2,4,8):
        cell=out/f'microbatch-{size}'
        code=launch(study, args.development,args.checkpoint,cell,STRATEGIES[1],'state-first',0,size,repeats=3)
        entry={'candidate_microbatch':size,'exit_code':code}
        if not code:
            s=read_json(cell/'summary.json');entry.update(rate=s['metrics']['request_throughput_rps'],gpu_uuid=s['gpu_uuid'])
        entries.append(entry)
    feasible=[e for e in entries if e['exit_code']==0]
    if not feasible:raise RuntimeError('No development microbatch fits')
    reference_cell = out / f"microbatch-{min(e['candidate_microbatch'] for e in feasible)}"
    expected = read_json(reference_cell / 'replay-000.json')['records']
    for entry in feasible:
        cell = out / f"microbatch-{entry['candidate_microbatch']}"
        summary = read_json(cell / 'summary.json')
        error, disagreements = 0., 0
        for name, sha in summary['replay_sha256'].items():
            if digest(cell / name) != sha:
                raise ValueError('Development replay hash mismatch')
            delta, changed = compare_records(read_json(cell / name)['records'], expected)
            error = max(error, delta); disagreements += changed
        entry.update(max_probability_error=error, decoded_disagreements=disagreements,
                     accepted=error <= 1e-5 and disagreements == 0 and summary['validation']['complete']
                     and summary['validation']['repeat_decisions_stable'])
    feasible = [entry for entry in feasible if entry['accepted']]
    if not feasible:
        write_json(out/'rejected-selection.json', {'attempts': entries})
        raise ValueError('No numerically accepted development microbatch')
    if len({e['gpu_uuid'] for e in feasible}) != 1:
        raise ValueError('Tuning workers used different GPUs')
    selected=max(feasible,key=lambda e:e['rate'])
    write_json(out/'selection.json',{'development_sha256':dev_manifest['requests_sha256'],
               'evaluation_sha256':eval_manifest['requests_sha256'],'trajectory_disjoint':True,
               'selected':selected,'attempts':entries,'source_hashes':sharing_sources(study)})


def analyze(out, study, checkpoint=None):
    from benchmarks.sharing.verify_saved import audit

    plan = read_json(out / 'plan.json')
    report = {'experiments': {}, 'all_accepted': True}
    for order in sorted({entry['order'] for entry in plan['experiments']}):
        entries = [entry for entry in plan['experiments'] if entry['order'] == order]
        reference = out / 'validation' / order
        ref = read_json(reference / 'summary.json')
        if ref['workload_sha256'] != plan['workload_sha256'] or ref['executor']['prompt_order'] != order:
            raise ValueError('Reference differs from planned input or order')
        cells = [out / entry['path'] for entry in entries]
        verified = audit(Path(plan['workload']), reference, cells, checkpoint or ref['config']['checkpoint_dir'])
        for entry, cell in zip(entries, cells):
            result = verified['workers'][str(cell)]
            if result['status'] in ('accepted', 'rejected'):
                summary = read_json(cell / 'summary.json')
                config = summary['config']
                if (config['strategy'] != entry['strategy'] or config['cache_tokens'] != entry['cache_tokens']
                        or config['candidate_microbatch'] != plan['selection']['selected']['candidate_microbatch']):
                    raise ValueError('Measured configuration differs from planned condition')
                result['phase_mean_latency_seconds'] = summary['phase_mean_latency_seconds']
                result['decoded_disagreements_across_replays'] = result['decoded_disagreements']
            report['all_accepted'] &= result['status'] == 'accepted'
            report['experiments'][entry['path']] = result
    write_json(out/'metrics.json',report)
    lines=[f'# {study.title()}-decision sharing results','','| Experiment | Status | Requests/s | Peak GiB | Accuracy |','|---|---|---:|---:|---:|']
    for name,r in report['experiments'].items():
        m=r.get('metrics',{})
        values=[f'{m[k]:.4f}' if m.get(k) is not None else '—' for k in ('request_throughput_rps','peak_allocated_gpu_gib','request_accuracy')]
        lines.append('| '+' | '.join([name,r['status'],*values])+' |')
    (out/'scorecard.md').write_text('\n'.join(lines)+'\n')
    return report


def check_results(report, study):
    # Full batching may exhaust memory on long prompts. All other rows need measurements.
    if not report['experiments']:
        raise ValueError('Empty sharing matrix')
    for path, result in report['experiments'].items():
        if result['status'] == 'accepted':
            continue
        if (study == 'long' and path.startswith('experiments/full-path-batching/')
                and result['status'] == 'oom'):
            continue
        raise ValueError(f"Unverified sharing condition {path}: {result['status']}")


def matrix(args, study):
    rows,manifest=load_workload(Path(args.workload));validate_episodes(rows)
    selected=read_json(args.selection)
    if not selected['selected']['accepted'] or not selected['trajectory_disjoint'] or selected['evaluation_sha256']!=manifest['requests_sha256'] or selected['source_hashes']!=sharing_sources(study):
        raise ValueError('Missing/mismatched development selection')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    microbatch=selected['selected']['candidate_microbatch']
    entries=[]
    for order in args.orders:
        for strategy,capacity in [(STRATEGIES[0],0),(STRATEGIES[1],0),(STRATEGIES[2],0),(STRATEGIES[3],4096),(STRATEGIES[3],8192)]:
            name=f'experiments/{strategy}'+(f'/cache-{capacity}' if capacity else '')+f'/{order}'
            entries.append({'path':name,'strategy':strategy,'cache_tokens':capacity,'order':order})
    random.Random(0).shuffle(entries)
    write_json(out/'plan.json',{'workload':str(Path(args.workload).resolve()),'workload_sha256':manifest['requests_sha256'],
                              'selection':selected,'source_hashes':sharing_sources(study),'experiments':entries})
    # Independent serial reference is correctness-only, separate from timed baseline.
    for order in args.orders:
        ref=out/'validation'/order
        if launch(study, args.workload,args.checkpoint,ref,STRATEGIES[1],order,0,1,repeats=1,warmup=0):
            raise RuntimeError('Independent correctness reference failed')
        if read_json(ref/'summary.json')['gpu_uuid']!=selected['selected']['gpu_uuid']:
            raise ValueError('Tuning and evaluation must use the same GPU')
    for entry in entries:
        code = launch(study, args.workload,args.checkpoint,out/entry['path'],entry['strategy'],entry['order'],entry['cache_tokens'],microbatch)
        if code:
            failure = out / entry['path'] / 'failure.json'
            if not failure.is_file():
                raise RuntimeError(f"Worker failed without a receipt: {entry['path']}")
            check_results({'experiments': {entry['path']: read_json(failure)}}, study)
    check_results(analyze(out, study, args.checkpoint), study)


def main(study):
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='action',required=True)
    w=subs.add_parser('worker');w.add_argument('--workload',required=True);w.add_argument('--out',required=True)
    w.add_argument('--config',required=True);w.add_argument('--device',default='cuda:0')
    w.add_argument('--warmup',type=int,default=1);w.add_argument('--repeats',type=int,default=5)
    t=subs.add_parser('tune');t.add_argument('--development',required=True);t.add_argument('--evaluation',required=True)
    t.add_argument('--checkpoint',required=True);t.add_argument('--out',required=True)
    m=subs.add_parser('matrix');m.add_argument('--workload',required=True);m.add_argument('--checkpoint',required=True)
    m.add_argument('--selection',required=True);m.add_argument('--out',required=True)
    m.add_argument('--orders',nargs='+',choices=['state-first', 'question-first'], default=['state-first'])
    a=subs.add_parser('analyze');a.add_argument('--out',required=True)
    a.add_argument('--checkpoint', help='Local pinned model metadata for offline verification')
    args=p.parse_args()
    if args.action=='worker':return worker(args, study)
    if args.action=='tune':return tune(args, study)
    if args.action=='matrix':return matrix(args, study)
    check_results(analyze(Path(args.out), study, args.checkpoint), study)
