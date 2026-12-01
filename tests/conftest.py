import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    from agentpipe import bench, resilience

    fast = resilience.Policy(enabled=True, backoff_seconds=0)
    monkeypatch.setattr(resilience, "RESILIENT", fast)
    monkeypatch.setitem(bench.MODES, "resilient", fast)
