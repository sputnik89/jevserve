"""Stream a frozen study to the allocated GPU and collect immutable evidence."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path, required=True)
    args = parser.parse_args()
    stage = args.stage.resolve()
    receipt = stage/'launch-receipt.json'
    if receipt.exists():
        raise ValueError('Use a fresh launch stage')
    source = stage/'source.tar.gz'
    shell = '''set -Eeuo pipefail
work="$(mktemp -d /tmp/jevserve-short-${SLURM_JOB_ID}-XXXXXX)"
cat > "$work/source.tar.gz"
tar -xzf "$work/source.tar.gz" -C "$work"
exec /bin/bash "$work/experiments/short-decision-sharing/run_gpu.sh" "$work"
'''
    command = ['srun','--account=gpu','--qos=csci5540','--partition=csci5540',
               '--gres=gpu:1','--cpus-per-task=4','--time=03:00:00','--nodelist=gpu33',
               '--chdir=/tmp','--job-name=jev-short-sharing','/bin/bash','-c',shell]
    info = {'status':'running_or_queued','command':command,'launcher_pid':os.getpid(),
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    receipt.write_text(json.dumps(info,indent=2)+'\n')
    with source.open('rb') as stream, (stage/'job.log').open('wb') as log:
        code = subprocess.run(command,stdin=stream,stdout=log,stderr=subprocess.STDOUT,
                              env=dict(os.environ,SLURM_CONF='/opt1/slurm/gpu-slurm.conf')).returncode
    info.update(exit_code=code,status='finished' if code == 0 else 'failed')
    log = (stage/'job.log').read_bytes()
    begin,end = b'JEVSERVE_RESULTS_BASE64_BEGIN\n',b'JEVSERVE_RESULTS_BASE64_END'
    if begin in log and end in log:
        archive = base64.b64decode(b''.join(log.split(begin,1)[1].split(end,1)[0].split()),validate=True)
        (stage/'results.tar.gz').write_bytes(archive)
        info.update(results_sha256=hashlib.sha256(archive).hexdigest(),results_bytes=len(archive))
    else:
        info['collection_error'] = 'No complete result archive in job output'
    receipt.write_text(json.dumps(info,indent=2)+'\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
