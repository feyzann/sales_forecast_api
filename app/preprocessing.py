from typing import Dict, Tuple

import numpy as np
import pandas as pd


def normalize(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Normalize 'y' column using standard score. Returns (df_norm, meta).

    Expects df with columns: 'ds' (datetime-like), 'y' (numeric).
    """
    if df.empty:
        return df.copy(), {"mean": 0.0, "std": 1.0}

    y = df["y"].astype(float)
    mean_val = float(y.mean())
    std_val = float(y.std(ddof=0))
    std_val = std_val if std_val != 0 else 1.0
    df_norm = df.copy()
    df_norm["y"] = (y - mean_val) / std_val
    return df_norm, {"mean": mean_val, "std": std_val}


def detect_and_clean_outliers(df: pd.DataFrame, iqr_factor: float = 1.5) -> pd.DataFrame:
    """Remove outliers in 'y' using the IQR method.

    Keeps rows within [Q1 - k*IQR, Q3 + k*IQR].
    """
    if df.empty:
        return df.copy()

    y = df["y"].astype(float)
    q1 = float(np.percentile(y, 25))
    q3 = float(np.percentile(y, 75))
    iqr = q3 - q1
    lower_bound = q1 - iqr_factor * iqr
    upper_bound = q3 + iqr_factor * iqr
    mask = (y >= lower_bound) & (y <= upper_bound)
    return df.loc[mask].reset_index(drop=True)


