#!/usr/bin/env python3
"""Sequential cluster orchestration respecting the one-submitted-job quota.

Run on linux1; prepare may already be running. Every subsequent stage gets a
fresh immutable source bundle, directory, allocation, and collection receipt.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time


def read(path):
    return json.loads(path.read_text())


def work_directory(stage):
    match=re.search(r'^WORK=(/tmp/jevserve-real-[^\n]+)$',(stage/'job.log').read_text(),re.M)
    if not match:raise ValueError('Node-local work directory missing from receipt log')
    return match.group(1)


def checked_bundle(stage):
    receipt=read(stage/'launch-receipt.json')
    if receipt.get('exit_code')!=0:raise RuntimeError(f'Stage failed: {stage}')
    archive=stage/'results.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=receipt['results_sha256']:
        raise ValueError('Collected result hash mismatch')
    return tarfile.open(archive)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-stage',type=Path,required=True)
    parser.add_argument('--source-stage',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    source=args.source_stage.resolve()/'source.tar.gz'
    shutil.copy2(source,out/'source.tar.gz')
    status={'status':'waiting_for_preparation','prepare_stage':str(args.prepare_stage.resolve()),
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'stages':{}}
    def publish():
        status['updated_unix']=time.time()
        temporary=out/'status.tmp';temporary.write_text(json.dumps(status,indent=2)+'\n');temporary.replace(out/'status.json')
        print(status['status'],flush=True)
    def run(name,mode,*extra):
        stage=out/name;stage.mkdir()
        shutil.copy2(out/'source.tar.gz',stage/'source.tar.gz')
        with tarfile.open(stage/'source.tar.gz') as tar:tar.extractall(stage/'source')
        cmd=['python3',str(stage/'source/experiments/real-decision-sharing/slurm_launch.py'),
             '--stage',str(stage),'--mode',mode,*extra]
        status['status']='running_'+name;status['stages'][name]={'stage':str(stage),'command':cmd};publish()
        with (stage/'launcher.log').open('w') as log:
            code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        status['stages'][name]['exit_code']=code;publish()
        if code:raise RuntimeError(f'{name} failed; retained logs and receipts at {stage}')
        return stage
    publish()
    try:
        prepare=args.prepare_stage.resolve()
        deadline=time.monotonic()+4*3600
        while True:
            receipt=read(prepare/'launch-receipt.json')
            if receipt['status'] in ('finished','failed'):break
            if time.monotonic()>deadline:raise TimeoutError('Preparation did not finish within four hours')
            time.sleep(30)
        with checked_bundle(prepare) as tar:
            pilot=json.load(tar.extractfile('results/prepared/pilot/manifest.json'))
            development=json.load(tar.extractfile('results/prepared/development/manifest.json'))
            proof=json.load(tar.extractfile('results/prepared/preparation.json'))
        if pilot['requests_sha256']!='cc2ae4dd3b2ca89526af617e8c2e388400a031e230d66ecb73dbd9b0c54b631f':
            raise ValueError('Pilot hash differs from original')
        if not proof['trajectory_disjoint'] or not proof['pilot_hash_verified']:raise ValueError('Preparation gate failed')
        status['datasets']={'pilot':pilot,'development':development};publish()
        dataset=work_directory(prepare)+'/results/prepared'
        tuning=run('microbatch-selection','tune','--dataset',dataset)
        with checked_bundle(tuning) as tar:
            selection=json.load(tar.extractfile('results/microbatch-selection/selection.json'))
        (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
        status['selection']=selection;publish()
        selection_path=work_directory(tuning)+'/results/microbatch-selection/selection.json'
        for order in ('state-first','question-first'):
            evaluation=run('evaluation-'+order,'evaluation','--dataset',dataset,'--selection',selection_path,'--order',order)
            with checked_bundle(evaluation) as tar:
                metrics=json.load(tar.extractfile('results/evaluation/metrics.json'))
            status['stages']['evaluation-'+order]['acceptance']={k:v['status'] for k,v in metrics['experiments'].items()};publish()
        status['status']='finished';publish()
    except BaseException as exc:
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}');publish();raise

if __name__=='__main__':main()
