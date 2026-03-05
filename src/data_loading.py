from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def load_boston_dataframe(cache_path: Path) -> pd.DataFrame:
    """Load Boston Housing data from OpenML and cache it locally."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        return _coerce_numeric(pd.read_csv(cache_path))

    local_data_home = Path("data/sklearn_cache")
    local_data_home.mkdir(parents=True, exist_ok=True)

    boston = fetch_openml(
        name="boston",
        version=1,
        as_frame=True,
        data_home=str(local_data_home),
    )
    X = _coerce_numeric(boston.data.copy())
    y = pd.to_numeric(boston.target, errors="coerce").rename("MEDV")

    df = pd.concat([X, y], axis=1)
    df.to_csv(cache_path, index=False)
    return df
