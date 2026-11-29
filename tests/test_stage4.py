import numpy as np
import pandas as pd
from mp297.monitor import last_fraction_by_date, mae_by_group, psi


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=500)
    assert psi(x, x) < 1e-6


def test_psi_shifted_is_large():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 1000), rng.normal(3, 1, 1000)) > 0.25


def test_mae_by_group():
    r = mae_by_group([1, 2, 3, 4], [1, 3, 3, 8], ["a", "a", "b", "b"])
    assert r == {"a": 0.5, "b": 2.0}


def test_last_fraction_by_date():
    df = pd.DataFrame({"record_id": list("abcdefghij"),
                       "date": [f"2026-07-{i:02d}" for i in range(10, 0, -1)]})
    first, last = last_fraction_by_date(df, 0.3)
    assert len(first) == 7 and len(last) == 3
    assert first["date"].max() < last["date"].min()
