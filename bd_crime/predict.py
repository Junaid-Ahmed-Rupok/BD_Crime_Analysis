"""Load the saved model and predict crime types for one or many incidents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .data import encode_features
from .schema import MODEL_DIR


class CrimePredictor:
    """Thin wrapper around the saved XGBoost model.

    Example::

        predictor = CrimePredictor.load()
        result = predictor.predict_one({"incident_month": 7, ...})
        result["prediction"], result["probabilities"]
    """

    def __init__(self, model, metadata: dict):
        self.model = model
        self.metadata = metadata
        self.features: list[str] = metadata["features"]
        self.classes: list[str] = metadata["classes"]

    @classmethod
    def load(cls, model_dir: str | Path = MODEL_DIR) -> "CrimePredictor":
        from xgboost import XGBClassifier

        model_dir = Path(model_dir)
        metadata = json.loads((model_dir / "metadata.json").read_text())
        model = XGBClassifier()
        model.load_model(model_dir / metadata["model_file"])
        return cls(model, metadata)

    def predict_batch(self, rows: pd.DataFrame | Iterable[Mapping], allow_missing: bool = False) -> pd.DataFrame:
        """Predict for many incidents.

        ``rows`` is a DataFrame or a list of dicts with the raw feature
        columns (see ``bd_crime.schema.FEATURE_DESCRIPTIONS``). Extra columns
        are ignored. Returns a DataFrame with ``prediction``, ``confidence``
        and one ``prob_<class>`` column per class, in the input order.
        """
        df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        if df.empty:
            raise ValueError("No rows to predict.")
        X = encode_features(df, allow_missing=allow_missing)
        proba = self.model.predict_proba(X[self.features]).astype(float)
        idx = proba.argmax(axis=1)
        out = pd.DataFrame({
            "prediction": [self.classes[i] for i in idx],
            "confidence": proba.max(axis=1).round(4),
        }, index=df.index)
        for j, c in enumerate(self.classes):
            out[f"prob_{c}"] = proba[:, j].round(4)
        return out

    def predict_one(self, row: Mapping, allow_missing: bool = False) -> dict:
        """Predict for one incident given as a dict of raw feature values.

        Returns ``{"prediction", "confidence", "probabilities",
        "missing_features"}``.
        """
        missing = [f for f in self.features if f not in row or row[f] is None]
        clean_row = {k: (np.nan if v is None else v) for k, v in row.items()}
        res = self.predict_batch([clean_row], allow_missing=allow_missing).iloc[0]
        return {
            "prediction": res["prediction"],
            "confidence": float(res["confidence"]),
            "probabilities": {c: float(res[f"prob_{c}"]) for c in self.classes},
            "missing_features": missing,
        }
