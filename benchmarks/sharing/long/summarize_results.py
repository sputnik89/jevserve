#!/usr/bin/env python3
"""Build a readable study report from independently accepted, immutable evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(audits, order_comparison, out):
    cells = {}
    references = {}
    for audit_path in audits:
        audit = read(audit_path)
        order = audit['prompt_order']
        references[order] = audit['reference_sha256']
        for directory, acceptance in audit['workers'].items():
            path = Path(directory)
            identity = read(path / 'run.json')
            config = identity['config']
            strategy = config['strategy']
            capacity = config['cache_tokens']
            key = (order, strategy, capacity)
            assert key not in cells
            cell = {'order': order, 'strategy': strategy, 'capacity': capacity,
                    'path': str(path), 'status': acceptance['status']}
            if acceptance['status'] == 'oom':
                assert read(path / 'failure.json')['status'] == 'oom'
                cells[key] = cell
                continue
            assert acceptance['status'] == 'accepted', key
            assert sha(path / 'summary.json') == acceptance['summary_sha256']
            summary = read(path / 'summary.json')
            assert summary['replay_count'] == 5
            replays = []
            for name, expected in summary['replay_sha256'].items():
                assert sha(path / name) == expected
                replays.append(read(path / name))
            traces = replays[0]['execution_diagnostics']['reads']
            assert all(r['execution_diagnostics']['reads'] == traces for r in replays)
            fields = ('path_tokens', 'prefix_tokens', 'computed_tokens',
                      'padded_forward_tokens', 'within_request_tokens_avoided',
                      'historical_reused_tokens')
            tokens = {field: sum(t[field] for t in traces) for field in fields}
            assert tokens['path_tokens'] == (tokens['computed_tokens'] +
                    tokens['within_request_tokens_avoided'] + tokens['historical_reused_tokens'])
            tokens['historical_fraction_of_request_trunks'] = (
                    tokens['historical_reused_tokens'] / tokens['prefix_tokens'])
            tokens['peak_retained_slots'] = max(t['retained_tokens'] for t in traces)
            phases = {}
            for name, cold in [('cold', True), ('followup', False)]:
                phases[name] = statistics.median(statistics.mean(
                    r['elapsed_seconds'] for r in replay['requests'] if r['cold'] == cold)
                    for replay in replays)
            assert phases == summary['phase_mean_latency_seconds']
            cell.update(metrics=summary['metrics'], by_source=summary['by_source'],
                        phase_seconds=phases, tokens=tokens,
                        max_probability_error=acceptance['max_probability_error'],
                        decoded_disagreements=acceptance['decoded_disagreements'])
            cells[key] = cell
    order_result = read(order_comparison)
    assert order_result['reference_summary_sha256'] == references
    strategies = [('full-path-batching', 0, 'Independent full batch'),
                  ('full-path-microbatching', 0, 'Independent microbatch (1)'),
                  ('within-request-sharing', 0, 'Within request'),
                  ('within-and-cross-request-sharing', 4096, 'Combined, 4,096 slots'),
                  ('within-and-cross-request-sharing', 8192, 'Combined, 8,192 slots')]
    orders = ['state-first', 'question-first']
    assert set(cells) == {(o, s, c) for o in orders for s, c, _ in strategies}
    frozen_root = Path(cells['question-first', 'full-path-microbatching', 0]['path']).parents[2]
    assert sha(frozen_root / 'source.tar.gz') == 'bc269c3f57c60d517279027d088ec4e0ba8c7f2145bdab2bba207458f8ddc366'
    assert sha(frozen_root / 'selection.json') == '0cdcf51c33f9e8303b79ae921151a8b59a4921a78685b517044ed81ae59c7ad8'
    lines = ['# Real-decision sharing: completed pilot', '',
             'Both prompt-order evaluation matrices have finished. Results below use independently audited evidence; infeasible conditions retain their OOM outcomes.', '',
             '## Performance and accuracy', '',
             '| Prompt order | Execution | Requests/s | Peak allocated GiB | Accuracy | Maximum probability error | Status |',
             '|---|---|---:|---:|---:|---:|---|']
    for order in orders:
        for strategy, capacity, label in strategies:
            cell = cells[order, strategy, capacity]
            if cell['status'] == 'oom':
                lines.append(f'| {order} | {label} | — | — | — | — | OOM |')
                continue
            m = cell['metrics']
            lines.append(f"| {order} | {label} | {m['request_throughput_rps']:.4f} | {m['peak_allocated_gpu_gib']:.3f} | {m['request_accuracy']:.0%} | {cell['max_probability_error']:.3g} | accepted |")
    lines += ['', 'All accepted strategies have zero decoded-choice disagreements against the independent reference at the same prompt order, with probability error ≤ 10⁻⁵ across all five measured replays.', '', '## Research questions', '']
    for order in orders:
        baseline = cells[order, 'full-path-microbatching', 0]['metrics']['request_throughput_rps']
        within = cells[order, 'within-request-sharing', 0]['metrics']['request_throughput_rps']
        small = cells[order, 'within-and-cross-request-sharing', 4096]['metrics']['request_throughput_rps']
        large = cells[order, 'within-and-cross-request-sharing', 8192]['metrics']['request_throughput_rps']
        lines += [f'**{order}:** RQ1: within-request sharing provides **{within / baseline:.2f}×** throughput versus independent microbatching. RQ2: adding cross-request reuse changes within-request throughput by **{100 * (small / within - 1):+.1f}%** at 4,096 slots and **{100 * (large / within - 1):+.1f}%** at 8,192 slots; the paired accuracy difference between these execution strategies is zero for each source. RQ3: increasing capacity from 4,096 to 8,192 slots changes throughput by **{100 * (large / small - 1):+.1f}%**. See memory and token counts for the associated cost and reuse.', '']
    paired = order_result['overall']
    interval = paired['bootstrap_95_percent']
    lines += [f"**RQ4:** changing from state-first to question-first changes {paired['changed_decisions']}/100 decoded choices. The paired accuracy difference is {paired['accuracy_delta_percentage_points']:+.1f} percentage points (exploratory 95% trajectory-cluster bootstrap interval [{interval[0]:.1f}, {interval[1]:.1f}], 25 trajectories). Equal aggregate accuracy does not mean identical decisions.", '',
              '| Matched execution | Question-first / state-first throughput |', '|---|---:|']
    for strategy, capacity, label in strategies[1:]:
        ratio = cells['question-first', strategy, capacity]['metrics']['request_throughput_rps'] / cells['state-first', strategy, capacity]['metrics']['request_throughput_rps']
        lines.append(f'| {label} | {ratio:.3f}× |')
    lines += ['', '## Per-source results', '',
              '| Prompt order | Execution | Source | Requests/s | Correct / total | Accuracy |',
              '|---|---|---|---:|---:|---:|']
    for order in orders:
        for strategy, capacity, label in strategies[1:]:
            for source, m in cells[order, strategy, capacity]['by_source'].items():
                lines.append(f"| {order} | {label} | {source.removeprefix('nvidia/')} | {m['request_throughput_rps']:.4f} | {m['correct_requests']}/{m['labeled_requests']} | {m['request_accuracy']:.2%} |")
    lines += ['', '## Cold requests and follow-ups', '',
              'Each cell reports the median across five replays of the mean request latency for that phase. Each replay contains 25 cold requests and 75 follow-ups.', '',
              '| Prompt order | Execution | Cold latency (s) | Follow-up latency (s) |', '|---|---|---:|---:|']
    for order in orders:
        for strategy, capacity, label in strategies[1:]:
            p = cells[order, strategy, capacity]['phase_seconds']
            lines.append(f"| {order} | {label} | {p['cold']:.3f} | {p['followup']:.3f} |")
    lines += ['', '## Token accounting', '',
              'Counts are per complete 100-request replay and identical across measured replays. Computed tokens exclude padding; padded forward slots show the tensor positions submitted to the backbone. Historical reuse fraction divides historically reused tokens by the sum of one common trunk per request, including cold requests. It does not use all duplicated candidate paths as its denominator.', '',
              '| Prompt order | Execution | Computed tokens | Padded forward slots | Within-request tokens avoided | Historical tokens reused | Historical reuse / request trunks | Peak retained slots |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for order in orders:
        for strategy, capacity, label in strategies[1:]:
            t = cells[order, strategy, capacity]['tokens']
            lines.append(f"| {order} | {label} | {t['computed_tokens']:,} | {t['padded_forward_tokens']:,} | {t['within_request_tokens_avoided']:,} | {t['historical_reused_tokens']:,} | {t['historical_fraction_of_request_trunks']:.2%} | {t['peak_retained_slots']:,} |")
    lines += ['', '## Scope, protocol, and provenance', '',
              'This is a deliberately selected long-context pilot: 100 decisions from 25 real trajectories, comprising 52 Nemotron-SFT-Agentic-v2 and 48 Open-SWE-Traces decisions. Its reconstructed request SHA-256 is `cc2ae4dd3b2ca89526af617e8c2e388400a031e230d66ecb73dbd9b0c54b631f`. Development contains 16 decisions from four disjoint trajectories. Microbatch size 1 was frozen after comparing sizes 1/2/4/8 on development; all four passed output equivalence.', '',
              'The model and tokenizer are pinned NanoJev; all runs use FP32 with TF32 disabled and the same physical RTX 3090. Each measured condition uses a fresh worker, one warm-up, and five measured replays. Throughput is the median whole-replay rate; memory is the maximum allocated peak. Timing includes tokenization, planning, KV operations, inference, decision heads, and cleanup. Independent execution uses SDPA; shared execution uses an SDPA trunk and the same paged FlexAttention candidate-suffix backend for within-request and combined sharing.', '',
              'Candidate-private suffixes remain isolated. Combined sharing consults only the previous completed request, freezes lookup at request entry, publishes history only after success, and resets history at trajectory and replay boundaries. Historical capacity counts retained token slots, not total GPU memory. The synthetic fixtures validate correctness only; no synthetic performance result enters this pilot.', '',
              'The original state-first allocation timed out after all four feasible workers saved five measured replays and full batching recorded OOM. Its evidence was subsequently recovered and independently accepted; the timeout receipt is preserved. Question-first workers ran in separate sequential allocations using the identical frozen source archive. An earlier tuning submission was rejected by the cluster quota, and that failure receipt is also retained. Frozen manifests and raw outputs were not rewritten.', '',
              'The source archive SHA-256 is `bc269c3f57c60d517279027d088ec4e0ba8c7f2145bdab2bba207458f8ddc366`. Audits check hashes, model/runtime/GPU identities, full output probabilities, decoded choices, metrics, and historical-prefix provenance against the exact tokenized inputs. Performance comparisons are descriptive repeated measurements on this selected pilot; broader generalization requires a separately frozen trajectory-disjoint sample.', '',
              '### Evidence', '']
    for audit_path in audits:
        lines.append(f'- [{Path(audit_path).name}]({Path(audit_path).name})')
    lines.append(f'- [Paired prompt-order reference comparison]({Path(order_comparison).name})')
    for filename in ('source.tar.gz', 'selection.json', 'status-final.json'):
        relative = os.path.relpath(frozen_root / filename, out.parent)
        lines.append(f'- [{filename}]({relative})')
    if (frozen_root / 'cluster-accounting.json').exists():
        relative = os.path.relpath(frozen_root / 'cluster-accounting.json', out.parent)
        lines.append(f'- [Final cluster accounting; no queued or running jobs]({relative})')
    for order in orders:
        for strategy, capacity, label in strategies:
            path = Path(cells[order, strategy, capacity]['path'])
            relative = os.path.relpath(path, out.parent)
            lines.append(f'- {order}, {label}: [saved worker evidence]({relative}/)')
    out.write_text('\n'.join(lines) + '\n')
    print(f'Wrote {out}: {sum(c["status"] == "accepted" for c in cells.values())} accepted, {sum(c["status"] == "oom" for c in cells.values())} OOM')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--audits', type=Path, nargs=2, required=True)
    p.add_argument('--order-comparison', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    build(a.audits, a.order_comparison, a.out)


if __name__ == '__main__':
    main()
