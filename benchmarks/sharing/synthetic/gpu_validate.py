#!/usr/bin/env python3
"""Full-checkpoint CUDA preflight of the real stripped-input inference boundary."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent

from benchmarks.sharing.synthetic.executors import IntraRequestStateExecution
from backend.contract import model_input, read_json, validate_response, write_json
from backend.workloads.public import tokenizer_tools
from backend.utils.memory import MemoryLedger
from backend.model.nanojev import NanoJevExecutor
from benchmarks.sharing.synthetic.workload import make_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    import torch
    if Path(args.out).exists():
        raise ValueError('CUDA preflight output already exists')
    config = {**read_json(HERE / 'setup.json'), 'state_tokens': [64, 129], 'samples_per_length': 1}
    tokenizer, _, _ = tokenizer_tools(args.checkpoint)
    rows = make_rows(config, tokenizer)
    baseline = NanoJevExecutor({'checkpoint_dir': str(Path(args.checkpoint).resolve()), 'precision': 'fp32',
                               'batch_questions': 1, 'max_length': 8192, 'seed': 0,
                               'memory_components': False}, MemoryLedger())
    prefix = IntraRequestStateExecution(baseline.predictor, baseline.upstream)
    checks = []
    for length in config['state_tokens']:
        row = rows[length][0]
        request = model_input(row)
        shapes = []
        hook = baseline.predictor.model.backbone.register_forward_pre_hook(
            lambda module, args, kwargs: shapes.append(list(kwargs['input_ids'].shape)), with_kwargs=True)
        maximum = 0.0
        try:
            expected = baseline.predict_batch([request])[row['id']]
            for _ in range(2):
                actual = prefix.predict([request])[row['id']]
                if validate_response(row, actual) != validate_response(row, expected):
                    raise ValueError('CUDA prefix execution changed a decoded answer')
                for cid, probability in expected['s0']['q0'].items():
                    error = abs(actual['s0']['q0'][cid] - probability)
                    maximum = max(maximum, error)
                    if error > config['absolute_probability_tolerance']:
                        raise ValueError('CUDA prefix probability difference exceeds the declared tolerance')
        finally:
            hook.remove()
            prefix.clear()
        suffix = shapes[0][1] - length
        target = [[4, length + suffix], [1, length], [4, suffix], [1, length], [4, suffix]]
        if shapes != target or prefix.pool.allocator.occupied:
            raise ValueError('Incorrect CUDA forward shapes or prefix survived a request')
        checks.append({'state_tokens': length, 'forward_shapes': shapes, 'maximum_probability_error': maximum})
    torch.cuda.synchronize()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {'passed': True, 'sharing_scope': 'intra_request_only', 'checks': checks,
                         'checkpoint_sha256': baseline.metadata()['checkpoint_sha256'],
                         'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
                         'note': 'Full checkpoint and actual CUDA kernels; diagnostic checks, not benchmark timings.'})
    print('Full-checkpoint CUDA prefix preflight passed:', checks, flush=True)


if __name__ == '__main__':
    main()
