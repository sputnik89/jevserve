#!/usr/bin/env python3
"""Launch from linux1, streaming sources/results when GPU home mounts are absent."""

import argparse
import base64
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, help="New staging directory on the cluster login host")
    parser.add_argument("--node", default="gpu33")
    parser.add_argument("--reuse-work", help="Prior node-local experiment work directory on the same node")
    args = parser.parse_args()
    stage = Path(args.stage).resolve()
    receipt = stage / "launch-receipt.json"
    if receipt.exists():
        raise ValueError("This stage already has a launch receipt; use a new stage")
    source = stage / "source.tar.gz"
    assets = stage / "asset-receipt.json"
    streaming = assets.exists() and json.loads(assets.read_text())["status"] == "ready_stream"
    if not source.is_file() and not streaming:
        raise ValueError("Upload source.tar.gz or prepare verified streaming assets before launching")
    bootstrap = '''set -Eeuo pipefail
work="$(mktemp -d /tmp/jevserve-intra-${SLURM_JOB_ID}-XXXXXX)"
cat > "$work/source.tar.gz"
tar -xzf "$work/source.tar.gz" -C "$work"
'''
    if args.reuse_work:
        if not args.reuse_work.startswith('/tmp/jevserve-intra-'):
            raise ValueError('Reusable assets must be in a prior experiment work directory')
        bootstrap += 'previous=' + shlex.quote(args.reuse_work) + '\n'
        bootstrap += '''test -d "$previous/offline-model"
test -d "$previous/offline-wheels"
ln -s "$previous/offline-model" "$work/offline-model"
ln -s "$previous/offline-wheels" "$work/offline-wheels"
cp "$previous/offline-assets.json" "$work/offline-assets.json"
'''
    bootstrap += 'exec /bin/bash "$work/experiments/intra-request-state-length/run_gpu.sh" "$work"\n'
    command = ["srun", "--account=gpu", "--qos=csci5540", "--partition=csci5540", "--gres=gpu:1",
               "--cpus-per-task=4", "--time=03:00:00", "--chdir=/tmp", "--job-name=jev-intra-len",
               "--nodelist=" + args.node, "/bin/bash", "-c", bootstrap]
    env = dict(os.environ, SLURM_CONF="/opt1/slurm/gpu-slurm.conf")
    metadata = {"status": "launching", "command": command, "frontend_pid": os.getpid(),
                "sharing_scope": "intra_request_only", "node": args.node, "reused_node_work": args.reuse_work,
                "source_mode": "verified_offline_stream" if streaming else "archive",
                "source_sha256": None if streaming else file_sha256(source)}
    receipt.write_text(json.dumps(metadata, indent=2) + "\n")
    producer = None
    stream_log = None
    if streaming:
        stream_log = (stage / "source-stream.log").open("wb")
        producer = subprocess.Popen(["python3", str(stage / "source/experiments/intra-request-state-length/stage_assets.py"),
                                     "--stage", str(stage), "--stream"], stdout=subprocess.PIPE, stderr=stream_log)
        stdin = producer.stdout
    else:
        stdin = source.open("rb")
    with stdin, (stage / "job.log").open("wb") as log:
        process = subprocess.Popen(command, stdin=stdin, stdout=log, stderr=subprocess.STDOUT, env=env)
        metadata.update(status="running_or_queued", srun_pid=process.pid)
        receipt.write_text(json.dumps(metadata, indent=2) + "\n")
        code = process.wait()
    if producer is not None:
        producer_code = producer.wait()
        stream_log.close()
        metadata["source_stream_exit_code"] = producer_code
        if producer_code:
            code = code or producer_code
        progress = stage / "source-stream.json"
        if progress.exists():
            metadata["source_stream"] = json.loads(progress.read_text())
            metadata["source_sha256"] = metadata["source_stream"].get("source_sha256")
    metadata.update(exit_code=code, status="finished" if code == 0 else "failed")
    log = (stage / "job.log").read_bytes()
    begin, end = b"JEVSERVE_RESULTS_BASE64_BEGIN\n", b"JEVSERVE_RESULTS_BASE64_END"
    if begin in log and end in log:
        encoded = log.split(begin, 1)[1].split(end, 1)[0]
        archive = base64.b64decode(b"".join(encoded.split()), validate=True)
        (stage / "results.tar.gz").write_bytes(archive)
        metadata["results_sha256"] = hashlib.sha256(archive).hexdigest()
        metadata["results_bytes"] = len(archive)
    else:
        metadata["collection_error"] = "No completed result archive in the Slurm output"
    receipt.write_text(json.dumps(metadata, indent=2) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
