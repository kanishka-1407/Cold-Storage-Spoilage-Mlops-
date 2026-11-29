"""Stage 4 monitoring helpers: PSI drift and MAE per group."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

EPS = 1e-4


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index. Bin edges come from quantiles of `expected`."""
    e = pd.Series(expected).dropna().to_numpy(dtype=float)
    a = pd.Series(actual).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e_pct = np.histogram(e, bins=edges)[0] / len(e)
    a_pct = np.histogram(a, bins=edges)[0] / len(a)
    e_pct, a_pct = np.clip(e_pct, EPS, None), np.clip(a_pct, EPS, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def psi_table(ref: pd.DataFrame, new: pd.DataFrame, features: list[str], bins: int = 10) -> dict:
    return {f: round(psi(ref[f], new[f], bins), 4) for f in features}


def mae_by_group(y_true, y_pred, groups) -> dict:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred), "g": np.asarray(groups)})
    return {str(g): round(float(mean_absolute_error(d["y"], d["p"])), 4) for g, d in df.groupby("g")}


def last_fraction_by_date(df: pd.DataFrame, frac: float = 0.3):
    """Return (first part, last `frac` part) of df ordered by date then record_id."""
    d = df.sort_values(["date", "record_id"], kind="mergesort").reset_index(drop=True)
    cut = len(d) - int(round(len(d) * frac))
    return d.iloc[:cut].copy(), d.iloc[cut:].copy()
