"""Source snapshots for standalone scheduling and reproducible campaigns."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO = PACKAGE_ROOT.parent if PACKAGE_ROOT.name == 'src' else PACKAGE_ROOT


def source_paths(repo):
    """Include the experiment drivers in a checkout and only installed code in a wheel."""
    checkout = (repo / 'src/scheduler').is_dir()
    source = repo / 'src' if checkout else repo
    roots = [source / 'scheduler', source / 'backend']
    files = []
    if checkout:
        roots.extend([repo / 'benchmarks/common', repo / 'benchmarks/scheduling', repo / 'tests/scheduler',
                      repo / 'tests/benchmarks/scheduling'])
        files.extend([repo / 'requirements/gpu.txt', repo / 'pyproject.toml', repo / 'scripts/benchmark_env.sh'])
    for root in roots:
        files.extend(p for p in root.rglob('*') if p.suffix in {'.py', '.json', '.sh', '.txt'})
    # The published comparison is independent of the code and inputs for a new run.
    published = repo / 'benchmarks/scheduling/metrics.json'
    return sorted(path for path in files if path != published)
