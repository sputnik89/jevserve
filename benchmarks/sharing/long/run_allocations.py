#!/usr/bin/env python3
"""Run a frozen experiment per allocation; preserve each worker's source identity."""
import argparse,base64,hashlib,json,os,shlex,shutil,subprocess,tarfile,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--dataset',required=True);p.add_argument('--order',default='question-first')
    p.add_argument('--checkpoint', default=os.environ.get('JEV_CHECKPOINT'), required=not os.environ.get('JEV_CHECKPOINT'),
                   help='Checkpoint on the GPU node (defaults to JEV_CHECKPOINT)')
    args=p.parse_args();root=args.out.resolve();root.mkdir(parents=True,exist_ok=False)
    selection=json.loads(args.selection.read_text());size=selection['selected']['candidate_microbatch']
    shutil.copy2(args.source,root/'source.tar.gz');shutil.copy2(args.selection,root/'selection.json')
    experiments=[('reference','full-path-microbatching',0,1,0,1),
                 ('within-request-sharing','within-request-sharing',0,size,1,5),
                 ('full-path-microbatching','full-path-microbatching',0,size,1,5),
                 ('full-path-batching','full-path-batching',0,size,1,5),
                 ('combined-cache-8192','within-and-cross-request-sharing',8192,size,1,5),
                 ('combined-cache-4096','within-and-cross-request-sharing',4096,size,1,5)]
    status={'status':'starting','order':args.order,'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),
            'selection':selection['selected'],'stages':{}}
    def save():
        status['updated_unix']=time.time();q=root/'status.tmp';q.write_text(json.dumps(status,indent=2)+'\n');q.replace(root/'status.json')
    save()
    for name,strategy,capacity,microbatch,warmup,repeats in experiments:
        stage=root/name;stage.mkdir();status.update(status='running',active=name);save()
        config={'checkpoint_dir':args.checkpoint,'precision':'fp32','seed':0,
                'batch_questions':1,'memory_components':False,'strategy':strategy,'prompt_order':args.order,
                'cache_tokens':capacity,'candidate_microbatch':microbatch}
        (stage/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        shell='''set -Eeuo pipefail
work="$(mktemp -d /tmp/jevserve-real-${SLURM_JOB_ID}-XXXXXX)"
cat > "$work/source.tar.gz"
tar -xzf "$work/source.tar.gz" -C "$work"
mkdir "$work/results"
finish() {
 code=$?
 trap - EXIT
 printf '%s\\n' "$code" > "$work/results/exit-code.txt"
 tar -czf "$work/results.tar.gz" -C "$work" results
 printf '\\nJEVSERVE_RESULTS_BASE64_BEGIN\\n'
 base64 -w 76 "$work/results.tar.gz"
 printf 'JEVSERVE_RESULTS_BASE64_END\\n'
 exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM
printf 'WORK=%s\\nJOB=%s\\n' "$work" "$SLURM_JOB_ID"
runtime="$work/runtime"
mkdir -p "$runtime/tmp" "$runtime/cache"
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache" HF_HOME="$runtime/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/inductor" TRITON_CACHE_DIR="$runtime/cache/triton"
export CUDA_CACHE_PATH="$runtime/cache/cuda" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$work"
export PYTHONPATH="$work/src:$work"
'''
        shell+='printf %s '+shlex.quote(json.dumps(config))+' > "$work/config.json"\n'
        shell+='"${PYTHON_BIN:-python3}" -m benchmarks.sharing.long.run worker --workload '+shlex.quote(args.dataset+'/pilot')+' --out "$work/results/worker" --config "$work/config.json" --warmup '+str(warmup)+' --repeats '+str(repeats)+'\n'
        cmd=['srun','--account=gpu','--qos=csci5540','--partition=csci5540','--gres=gpu:1','--cpus-per-task=4',
             '--time=03:00:00','--nodelist=gpu33','--chdir=/tmp','--job-name=jev-'+name[:15],'/bin/bash','-c',shell]
        receipt={'status':'running_or_queued','command':cmd,'source_sha256':status['source_sha256'],'config':config}
        (stage/'launch-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        with (root/'source.tar.gz').open('rb') as source,(stage/'job.log').open('wb') as log:
            code=subprocess.run(cmd,stdin=source,stdout=log,stderr=subprocess.STDOUT,
                                env=dict(os.environ,SLURM_CONF='/opt1/slurm/gpu-slurm.conf')).returncode
        receipt.update(exit_code=code,status='finished' if code==0 else 'failed')
        log=(stage/'job.log').read_bytes();begin=b'JEVSERVE_RESULTS_BASE64_BEGIN\n';end=b'JEVSERVE_RESULTS_BASE64_END'
        if begin in log and end in log:
            raw=base64.b64decode(b''.join(log.split(begin,1)[1].split(end,1)[0].split()),validate=True)
            (stage/'results.tar.gz').write_bytes(raw);receipt.update(results_sha256=hashlib.sha256(raw).hexdigest(),results_bytes=len(raw))
            with tarfile.open(stage/'results.tar.gz') as tar:
                names=tar.getnames()
                if 'results/worker/summary.json' in names:
                    summary=json.load(tar.extractfile('results/worker/summary.json'))
                    if summary['source_hashes']!=selection['source_hashes'] or summary['gpu_uuid']!=selection['selected']['gpu_uuid']:
                        raise ValueError('Frozen source/GPU identity changed')
                    receipt['metrics']=summary['metrics'];receipt['replay_count']=summary['replay_count']
                elif 'results/worker/failure.json' in names:
                    receipt['failure']=json.load(tar.extractfile('results/worker/failure.json'))
        (stage/'launch-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        status['stages'][name]={k:v for k,v in receipt.items() if k not in ['command','config']};save()
        if code and (name=='reference' or receipt.get('failure',{}).get('status')!='oom'):
            status['status']='failed';save();return 1
    status.update(status='finished',active=None);save()
    return 0

if __name__=='__main__':raise SystemExit(main())
