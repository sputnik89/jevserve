#!/usr/bin/env python3
"""Download verified offline assets on linux1, then stream them without duplication."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(stage):
    receipt_path = stage / 'asset-receipt.json'
    if receipt_path.exists():
        raise ValueError('Asset preparation already started for this stage')
    scratch = Path(tempfile.mkdtemp(prefix='jevserve-offline-kwzheng26-', dir='/var/tmp'))
    receipt = {'status': 'preparing', 'scratch': str(scratch), 'frontend_pid': os.getpid()}
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        if shutil.disk_usage(scratch).free < 4 * 1024**3:
            raise RuntimeError('Need at least 4 GiB of login-host /var/tmp space')
        # The three large wheels total <1.5 GiB. Serialize their temporary copies
        # to keep their peak + the current home usage under the checked 2.4 GiB quota.
        home_wheels = stage / 'offline-wheels-home'
        home_wheels.mkdir()
        home_gate = threading.Semaphore(1)
        wheels, model = scratch / 'offline-wheels', scratch / 'offline-model'
        wheels.mkdir()
        model.mkdir()
        requirements = scratch / 'requirements'
        requirements.mkdir()
        source = stage / 'source'
        lock = (source / 'benchmark/requirements-gpu.txt').read_text()
        blocks = [b for b in re.split(r'(?m)(?=^[a-z0-9][a-z0-9_.-]*==)', lock)
                  if re.match(r'[a-z0-9][a-z0-9_.-]*==', b)]
        target = ['--python-version', '3.12', '--implementation', 'cp', '--abi', 'cp312', '--abi', 'abi3', '--abi', 'none']
        platforms = [f'manylinux_2_{n}_x86_64' for n in range(39, 4, -1)]
        platforms += ['manylinux2014_x86_64', 'manylinux2010_x86_64', 'manylinux1_x86_64', 'linux_x86_64']
        for name in platforms:
            target.extend(['--platform', name])

        def wheel_job(block):
            name = re.match(r'([^=]+)==', block)[1]
            home = name in ('torch', 'nvidia-cudnn-cu13', 'nvidia-cublas')
            destination = home_wheels if home else wheels
            temporary = destination / 'tmp'
            temporary.mkdir(exist_ok=True)
            requirement = requirements / (name + '.txt')
            requirement.write_text(block)
            command = ['python3', '-m', 'pip', 'download', '--no-deps', '--require-hashes', '--no-cache-dir',
                       '--only-binary=:all:', '--progress-bar=off', '--dest', str(destination),
                       '-r', str(requirement)] + target
            if home:
                home_gate.acquire()
            try:
                with (requirements / (name + '.log')).open('w') as log:
                    subprocess.run(command, env=dict(os.environ, TMPDIR=str(temporary)),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
            finally:
                if home:
                    home_gate.release()
            print('WHEEL', name, 'verified', flush=True)

        release = json.loads((source / 'benchmark/jevbench/nanojev-release.json').read_text())

        def model_job(entry):
            destination = model / entry['path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            url = 'https://huggingface.co/{}/resolve/{}/{}'.format(
                release['repo_id'], release['revision'], entry['path'])
            subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--silent', '--show-error',
                            '--output', str(destination), url], check=True)
            if destination.stat().st_size != entry['bytes'] or sha256(destination) != entry['sha256']:
                raise ValueError('Pinned model hash mismatch: ' + entry['path'])
            print('MODEL', entry['path'], 'verified', flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(wheel_job, block) for block in blocks]
            futures += [pool.submit(model_job, entry) for entry in release['files']]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        metadata = json.load(urllib.request.urlopen('https://pypi.org/pypi/uv/0.12.13/json', timeout=30))
        uv = next(item for item in metadata['urls']
                  if item['filename'].endswith('manylinux_2_17_x86_64.manylinux2014_x86_64.whl'))
        uv_path = wheels / uv['filename']
        subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--silent', '--show-error',
                        '--output', str(uv_path), uv['url']], check=True)
        if sha256(uv_path) != uv['digests']['sha256']:
            raise ValueError('Bootstrap installer hash mismatch')
        manifest = {}
        for directory in (wheels, home_wheels):
            for path in directory.glob('*.whl'):
                manifest['offline-wheels/' + path.name] = {
                    'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)}
        for path in model.rglob('*'):
            if path.is_file():
                manifest['offline-model/' + str(path.relative_to(model))] = {
                    'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)}
        (stage / 'offline-assets.json').write_text(json.dumps(manifest, indent=2) + '\n')
        receipt.update(status='ready_stream', core_sha256=sha256(stage / 'core.tar.gz'),
                       bytes=sum(v['bytes'] for v in manifest.values()),
                       wheels=sum(name.startswith('offline-wheels/') for name in manifest), model_files=len(release['files']))
        print('OFFLINE ASSETS VERIFIED; READY TO STREAM', receipt['bytes'], flush=True)
    except Exception as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')


def stream(stage):
    receipt = json.loads((stage / 'asset-receipt.json').read_text())
    if receipt['status'] != 'ready_stream' or sha256(stage / 'core.tar.gz') != receipt['core_sha256']:
        raise ValueError('Assets/core are not ready')
    manifest = json.loads((stage / 'offline-assets.json').read_text())
    progress = stage / 'source-stream.json'

    class Writer:
        def __init__(self):
            self.digest, self.bytes, self.next_update = hashlib.sha256(), 0, 0

        def write(self, data):
            count = sys.stdout.buffer.write(data)
            self.digest.update(data[:count])
            self.bytes += count
            if time.monotonic() >= self.next_update:
                progress.write_text(json.dumps({'status': 'streaming', 'bytes': self.bytes}) + '\n')
                self.next_update = time.monotonic() + 10
            return count

        def flush(self):
            sys.stdout.buffer.flush()

    output = Writer()
    with gzip.GzipFile(fileobj=output, mode='wb', compresslevel=0, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as out, tarfile.open(stage / 'core.tar.gz', 'r:gz') as core:
            for member in core.getmembers():
                out.addfile(member, core.extractfile(member) if member.isfile() else None)
            for name, entry in sorted(manifest.items()):
                path = Path(entry['path'])
                if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
                    raise ValueError('Staged asset changed: ' + name)
                out.add(path, arcname=name, recursive=False)
            out.add(stage / 'offline-assets.json', arcname='offline-assets.json', recursive=False)
    output.flush()
    progress.write_text(json.dumps({'status': 'complete', 'bytes': output.bytes,
                                    'source_sha256': output.digest.hexdigest()}) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--stream', action='store_true')
    arguments = parser.parse_args()
    (stream if arguments.stream else prepare)(Path(arguments.stage).resolve())
