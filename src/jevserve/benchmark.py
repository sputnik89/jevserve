"""Compatibility entry point; use experiments/scheduler-benchmarks/benchmark.py."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[2] / 'experiments/scheduler-benchmarks/benchmark.py'), run_name='__main__')
