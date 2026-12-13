"""Hash the working sources used by a sharing study."""
from pathlib import Path

from backend.contract import digest

ROOT = Path(__file__).resolve().parents[2]


def sharing_sources(study):
    sharing = ROOT / 'benchmarks/sharing'
    files = [ROOT / 'requirements/gpu.txt', ROOT / 'requirements/gpu.in', ROOT / 'pyproject.toml',
             ROOT / 'benchmarks/__init__.py', *sharing.glob('*.py')]
    for folder in (ROOT / 'src/backend', ROOT / 'benchmarks/common', sharing / study):
        files.extend(p for p in folder.rglob('*') if p.suffix in {'.py', '.json', '.sh', '.txt'})
    # Published results are independent of the code and inputs for a new run.
    published = sharing / study / 'metrics.json'
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files) if p != published}
