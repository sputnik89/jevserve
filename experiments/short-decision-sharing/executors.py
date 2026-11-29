"""Short-study entry point for the shared choice/Boolean executor."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from jevserve.execution import DecisionExecution, DecisionExecutor, STRATEGIES

__all__ = ['DecisionExecution', 'DecisionExecutor', 'STRATEGIES']
