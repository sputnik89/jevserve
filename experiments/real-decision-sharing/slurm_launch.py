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
    parser.add_argument("--mode", choices=["preflight", "prepare", "tune", "evaluation"], default="preflight")
    parser.add_argument("--shard", help="Verified Parquet shard to stream from linux1")
    parser.add_argument("--dataset", help="Frozen dataset directory already on the allocated node")
    parser.add_argument("--selection", help="Frozen microbatch selection JSON already on the node")
    parser.add_argument("--order", choices=["state-first", "question-first"], default="state-first")
    parser.add_argument("--dependency", help="Slurm dependency, e.g. afterok:JOBID")
    args = parser.parse_args()
    stage = Path(args.stage).resolve()
    receipt = stage / "launch-receipt.json"
    if receipt.exists():
        raise ValueError("This stage already has a launch receipt; use a new stage")
    source = stage / "source.tar.gz"
    if not source.is_file():
        raise ValueError("Upload source.tar.gz first")
    bootstrap = 'set -Eeuo pipefail\nwork="$(mktemp -d /tmp/jevserve-real-${SLURM_JOB_ID}-XXXXXX)"\n'
    if args.shard:
        bootstrap += 'tar -xf - -C "$work"\n'
    else:
        bootstrap += 'cat > "$work/source.tar.gz"\ntar -xzf "$work/source.tar.gz" -C "$work"\n'
    if args.dataset:
        bootstrap += 'mkdir -p "$work/data/jev-decisions"\nln -s ' + shlex.quote(args.dataset) + ' "$work/data/jev-decisions/reconstructed-20261127"\n'
    if args.selection:
        bootstrap += 'ln -s ' + shlex.quote(args.selection) + ' "$work/selection.json"\n'
    bootstrap += 'exec /bin/bash "$work/experiments/real-decision-sharing/run_gpu.sh" "$work" ' + args.mode + ' ' + args.order + '\n'
    command = ["srun", "--account=gpu", "--qos=csci5540", "--partition=csci5540", "--gres=gpu:1",
               "--cpus-per-task=4", "--time=03:00:00", "--chdir=/tmp", "--job-name=jev-real-sharing",
               "--nodelist=" + args.node, "/bin/bash", "-c", bootstrap]
    if args.dependency:
        command.insert(1, "--dependency=" + args.dependency)
    env = dict(os.environ, SLURM_CONF="/opt1/slurm/gpu-slurm.conf")
    metadata = {"status": "launching", "command": command, "frontend_pid": os.getpid(),
                "sharing_scope": "intra_and_cross_request", "node": args.node, "dataset": args.dataset, "shard": args.shard,
                "source_mode": "source_and_shard_stream" if args.shard else "archive", "mode": args.mode, "order": args.order, "selection": args.selection, "dependency": args.dependency,
                "source_sha256": file_sha256(source)}
    receipt.write_text(json.dumps(metadata, indent=2) + "\n")
    producer = None
    if args.shard:
        shard = Path(args.shard).resolve()
        producer = subprocess.Popen(["tar", "-cf", "-", "-C", str(stage), "source.tar.gz",
                                     "-C", str(stage / "source"), ".", "-C", str(shard.parent), shard.name], stdout=subprocess.PIPE)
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
        metadata["source_stream_exit_code"] = producer_code
        if producer_code:
            code = code or producer_code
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
