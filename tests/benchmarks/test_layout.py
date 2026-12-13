"""Cross-check the paper's campaigns and the sources captured for replays."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend.contract import read_json
from backend.paths import checkpoint_dir, sharing_inputs
from benchmarks.common.provenance import ROOT, sharing_sources
from benchmarks.scheduling.matrix import paper_conditions
from scheduler.provenance import source_paths


class BenchmarkLayoutTests(unittest.TestCase):
    def test_shell_and_python_inputs_match_from_another_directory(self):
        with TemporaryDirectory(prefix='jev paths ') as directory:
            home = Path(directory)
            for overrides in [
                {},
                {'XDG_CACHE_HOME': str(home / 'cache')},
                {'JEV_HOME': str(home / 'shared')},
                {'JEV_DATA_DIR': str(home / 'datasets')},
                {'JEV_CHECKPOINT': str(home / 'model'), 'JEV_LONG_INPUTS': str(home / 'long')},
            ]:
                env = dict(HOME=directory, PATH=os.environ['PATH'], **overrides)
                with self.subTest(overrides=overrides), patch.dict(os.environ, env, clear=True):
                    output = subprocess.check_output([
                        'bash', '-c', 'source "$1"; printf "%s\\n" "$JEV_DATA_DIR" "$JEV_CHECKPOINT" '
                        '"$JEV_SHORT_INPUTS" "$JEV_LONG_INPUTS" "$JEV_SYNTHETIC_INPUTS" "$INPUTS" "$HF_HOME"',
                        'bash', str(ROOT / 'scripts/benchmark_env.sh')
                    ], cwd=directory, text=True)
                    shared = 'JEV_HOME' in overrides
                    cache = home / 'shared' if shared else Path(env.get('XDG_CACHE_HOME', home / '.cache')) / 'jevserve'
                    data = home / 'shared/data' if shared else Path(env.get('JEV_DATA_DIR', ROOT / 'benchmarks/data'))
                    streams = data / 'experiment-inputs' if shared else data
                    model = home / 'shared/models/nanojev' if shared else ROOT / 'asset/nanojev'
                    self.assertEqual(checkpoint_dir(), Path(env.get('JEV_CHECKPOINT', model)))
                    self.assertEqual(sharing_inputs('short'), streams / 'short')
                    self.assertEqual(sharing_inputs('long'), Path(env.get('JEV_LONG_INPUTS', streams / 'long')))
                    self.assertEqual(list(map(Path, output.splitlines())), [
                        data, checkpoint_dir(), sharing_inputs('short'), sharing_inputs('long'),
                        data / ('synthetic/paper-inputs' if shared else 'synthetic'),
                        data / ('scheduling/paper-inputs' if shared else 'scheduling'),
                        cache / 'cache/huggingface'])

    def test_dataset_setup_requires_model_metadata_before_downloads(self):
        with TemporaryDirectory() as directory:
            env = dict(os.environ, PYTHON_BIN=sys.executable, JEV_CHECKPOINT=directory,
                       HF_HUB_OFFLINE='1', JEV_SHORT_INPUTS=directory + '/short')
            result = subprocess.run(['bash', str(ROOT / 'scripts/setup_dataset.sh')], cwd=directory,
                                    env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('scripts/setup_model.sh', result.stderr)
            self.assertEqual(os.listdir(directory), [])

    def test_sharing_snapshots_include_engine_and_study(self):
        for study in ('synthetic', 'short', 'long'):
            with self.subTest(study=study):
                hashes = sharing_sources(study)
                self.assertIn('src/backend/execution.py', hashes)
                self.assertIn('src/backend/attention/paged_attention.py', hashes)
                self.assertIn('src/backend/model/nanojev-release.json', hashes)
                self.assertIn(f'benchmarks/sharing/{study}/run.py', hashes)
                self.assertIn('benchmarks/sharing/runner.py', hashes)
                self.assertNotIn(f'benchmarks/sharing/{study}/metrics.json', hashes)
                self.assertFalse(any(name.startswith(('local/', 'asset/', 'benchmarks/data/')) for name in hashes))

    def test_published_sharing_metrics_cover_the_paper_conditions(self):
        sharing = ROOT / 'benchmarks/sharing'
        synthetic = read_json(sharing / 'synthetic/metrics.json')
        setup = read_json(sharing / 'synthetic/setup.json')
        self.assertCountEqual([c['state_tokens'] for c in synthetic['cells']], setup['state_tokens'])
        for cell in synthetic['cells']:
            self.assertTrue(cell['accepted'])
            self.assertAlmostEqual(cell['prefix_speedup'],
                                   cell['prefix_requests_per_second'] / cell['batch_requests_per_second'])

        def conditions(study):
            config = read_json(sharing / study / 'configs/experiment-matrix.json')
            return [(exp['name'], cap) for exp in config['experiments']
                    for cap in exp.get('historical_cache_tokens', [0])]

        short = read_json(sharing / 'short/metrics.json')['completed']
        self.assertCountEqual(
            [(c['workload'], c['order'], c['strategy'], c['cache_tokens']) for c in short],
            [(name, 'state-first', strategy, cap) for name in ('public-eval', 'evolving-short', 'candidate-edits')
             for strategy, cap in conditions('short')])
        long = read_json(sharing / 'long/metrics.json')['experiments']
        self.assertCountEqual(long, [f'experiments/{strategy}' + (f'/cache-{cap}' if cap else '') + '/state-first'
                                     for strategy, cap in conditions('long')])
        self.assertEqual(long.pop('experiments/full-path-batching/state-first')['status'], 'oom')
        for audit in [c['audit'] for c in short] + list(long.values()):
            self.assertEqual(audit['status'], 'accepted')
            self.assertEqual(audit['replays_audited'], 5)
            self.assertEqual(audit['decoded_disagreements'], 0)
            self.assertLessEqual(audit['max_probability_error'], 1e-5)
            tokens = audit['tokens']
            self.assertEqual(tokens['path_tokens'], tokens['computed_tokens'] +
                             tokens['within_request_tokens_avoided'] + tokens['historical_reused_tokens'])

    def test_published_conditions_match_campaign_scripts(self):
        path = ROOT / 'benchmarks/scheduling/metrics.json'
        metrics = read_json(path)
        self.assertEqual(len(metrics), 29)
        self.assertCountEqual(paper_conditions(), metrics.keys())
        scripts = sorted((ROOT / 'benchmarks/scheduling').glob('run_*.sh'))
        snapshot = source_paths(ROOT)
        self.assertFalse(any(p.is_relative_to(ROOT / 'benchmarks/data') or p.is_relative_to(ROOT / 'asset')
                             for p in snapshot))
        self.assertIn(ROOT / 'scripts/benchmark_env.sh', snapshot)
        self.assertNotIn(path, snapshot)
        conditions = set()
        for script in scripts:
            self.assertIn(script, snapshot)
            output = subprocess.check_output(['bash', str(script), '--list'], text=True)
            conditions.update(output.splitlines())
        self.assertEqual(conditions, set(metrics))

    def test_sharing_failures_cannot_pass_as_long_batch_oom(self):
        from benchmarks.sharing.runner import check_results

        batch = 'experiments/full-path-batching/state-first'
        shared = 'experiments/within-request-sharing/state-first'
        check_results({'experiments': {batch: {'status': 'oom'}, shared: {'status': 'accepted'}}}, 'long')
        for study, path, status in [('short', batch, 'oom'), ('long', shared, 'oom'),
                                    ('long', batch, 'missing'), ('long', shared, 'rejected'),
                                    ('long', batch, 'failed')]:
            with self.subTest(study=study, path=path, status=status), self.assertRaises(ValueError):
                check_results({'experiments': {path: {'status': status}}}, study)

    def test_changed_inputs_rejected_even_with_matching_local_manifest(self):
        from backend.workloads.io import import_jsonl
        from benchmarks.common.inputs import SHORT, verify_inputs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            import_jsonl(ROOT / 'tests/fixtures/requests.jsonl', root / 'public-eval', {})
            with self.assertRaisesRegex(ValueError, 'differs from the paper workload'):
                verify_inputs(root, {'public-eval': SHORT['public-eval']})
