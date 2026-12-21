import pytest

from alpha_lab.data import synthetic
from alpha_lab.data.store import load_dataset
from alpha_lab.db import make_session
from alpha_lab.features.engine import compute


@pytest.fixture
def sessions(tmp_path):
    return make_session(f"sqlite:///{tmp_path}/t.db")


@pytest.fixture(scope="session")
def market(tmp_path_factory):
    """120 simulated sessions with a strong planted effect, shared read-only."""
    S = make_session(f"sqlite:///{tmp_path_factory.mktemp('m')}/m.db")
    with S() as s:
        synthetic.store(s, sessions=120, seed=5, edge_bps=30)
        ds = load_dataset(s, "BANKNIFTY", "NIFTY")
    return S, ds, compute(ds)
