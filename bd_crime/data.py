"""Loading and cleaning the crime data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import CATEGORICAL, CLASSES, DEFAULT_DATA, DROPPED, FEATURES, TARGET


def load_raw(path: str | Path = DEFAULT_DATA) -> pd.DataFrame:
    """Read the raw CSV (text labels and place names)."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values, drop duplicate rows and normalise text columns.

    Returns a copy with the text columns lower-cased and stripped. Labels stay
    as text; use :func:`encode_features` and :func:`encode_target` for the
    numbers the model needs.
    """
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Data is missing columns: {missing}")

    df = df.copy()
    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for col in text_cols:
        df[col] = df[col].map(lambda v: v.strip().lower() if isinstance(v, str) else v)

    df = df.dropna(subset=[TARGET])
    for col in df.columns:
        if df[col].isna().any():
            if col in text_cols:
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())

    df = df.drop_duplicates().reset_index(drop=True)

    unknown = sorted(set(df[TARGET]) - set(CLASSES))
    if unknown:
        raise ValueError(f"Unknown crime labels: {unknown}; expected {CLASSES}")
    return df.drop(columns=[c for c in DROPPED if c in df.columns])


def encode_features(df: pd.DataFrame, allow_missing: bool = False) -> pd.DataFrame:
    """Turn raw feature columns into the numeric matrix the model expects.

    Categorical columns are mapped to their index in the fixed category list.
    With ``allow_missing=True`` absent columns become NaN (XGBoost treats
    them as missing values); otherwise they raise ``ValueError``.
    """
    missing = [c for c in FEATURES if c not in df.columns]
    if missing and not allow_missing:
        raise ValueError(f"Missing input features: {missing}")

    out = pd.DataFrame(index=df.index)
    for col in FEATURES:
        if col not in df.columns:
            out[col] = np.nan
        elif col in CATEGORICAL:
            cats = CATEGORICAL[col]
            values = df[col].astype(str).str.strip().str.lower()
            bad = sorted(set(values[df[col].notna()]) - set(cats))
            if bad:
                raise ValueError(f"Unknown {col} value(s) {bad}; expected one of {cats}")
            out[col] = values.map({c: i for i, c in enumerate(cats)}).astype(float)
            out.loc[df[col].isna(), col] = np.nan
        else:
            out[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    return out


def encode_target(labels: pd.Series) -> np.ndarray:
    index = {c: i for i, c in enumerate(CLASSES)}
    return labels.map(index).to_numpy(dtype=int)
