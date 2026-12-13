"""Default input locations for Python entry points run without benchmark_env.sh."""
import os
from pathlib import Path


def checkout_root():
    source = Path(__file__).resolve().parents[1]
    return source.parent if source.name == "src" else Path.cwd()


def checkpoint_dir():
    shared = os.environ.get("JEV_HOME")
    default = Path(shared) / "models/nanojev" if shared else checkout_root() / "asset/nanojev"
    return Path(os.environ.get("JEV_CHECKPOINT") or os.environ.get("JEVBENCH_CHECKPOINT")
                or default).expanduser()


def sharing_inputs(study):
    shared = os.environ.get("JEV_HOME")
    default = Path(shared) / "data" if shared else checkout_root() / "benchmarks/data"
    data = Path(os.environ.get("JEV_DATA_DIR") or default)
    streams = data / "experiment-inputs" if shared else data
    return Path(os.environ.get(f"JEV_{study.upper()}_INPUTS") or streams / study).expanduser()
