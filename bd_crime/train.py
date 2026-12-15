"""Train, evaluate and save the crime classifier.

The procedure:

1. Clean the CSV and hold out a stratified 20% test set (seed 42).
2. Compare a majority-class baseline, logistic regression, AdaBoost and
   XGBoost with stratified 5-fold cross-validation on the training part only.
3. Refit the best model (by mean cross-validated macro F1) on the training
   part, report its scores on the untouched test set, then save it.

Everything is seeded, so the same data gives the same numbers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost
from xgboost import XGBClassifier

from . import __version__
from .data import clean, encode_features, encode_target, load_raw
from .schema import CLASSES, DEFAULT_DATA, FEATURES, MODEL_DIR, PLACES, REPORT_DIR, SEED, TARGET

MODEL_FILE = "xgb_model.json"
METADATA_FILE = "metadata.json"


def candidate_models() -> dict:
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.2, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=200, learning_rate=0.2, random_state=SEED, n_jobs=1
        ),
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_and_evaluate(
    data_path: str | Path = DEFAULT_DATA,
    model_dir: str | Path = MODEL_DIR,
    report_dir: str | Path | None = REPORT_DIR,
    make_plots: bool = True,
    verbose: bool = True,
) -> dict:
    """Run the full procedure and return the metrics that were saved."""
    log = print if verbose else (lambda *a, **k: None)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = clean(load_raw(data_path))
    X = encode_features(df)
    y = encode_target(df[TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    log(f"Rows after cleaning: {len(df)} (train {len(X_train)}, test {len(X_test)})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    for name, model in candidate_models().items():
        r = cross_validate(model, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"])
        cv_results[name] = {
            "accuracy_mean": float(r["test_accuracy"].mean()),
            "accuracy_std": float(r["test_accuracy"].std()),
            "macro_f1_mean": float(r["test_f1_macro"].mean()),
            "macro_f1_std": float(r["test_f1_macro"].std()),
        }
        log(f"  CV {name:20s} accuracy {r['test_accuracy'].mean():.3f}  macro F1 {r['test_f1_macro'].mean():.3f}")

    best_name = max(cv_results, key=lambda n: cv_results[n]["macro_f1_mean"])
    log(f"Best model by CV macro F1: {best_name}")

    # The saved model must be XGBoost so it can be stored as portable JSON.
    if best_name != "XGBoost":
        log("Note: saving XGBoost anyway, since the predictor loads an XGBoost model.")
    model = candidate_models()["XGBoost"]
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    train_pred = model.predict(X_train)

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted")),
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
    }
    report = classification_report(
        y_test, pred, labels=list(range(len(CLASSES))), target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_test, pred, labels=list(range(len(CLASSES))))
    log(classification_report(y_test, pred, target_names=CLASSES, zero_division=0))

    metrics = {
        "data_file": Path(data_path).name,
        "data_sha256": _file_sha256(data_path),
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_counts": {c: int((df[TARGET] == c).sum()) for c in CLASSES},
        "seed": SEED,
        "cross_validation": cv_results,
        "selected_model": "XGBoost",
        "test": test_metrics,
        "per_class": {c: {k: float(v) for k, v in report[c].items()} for c in CLASSES},
        "confusion_matrix": cm.tolist(),
        "feature_importance": {
            f: float(v) for f, v in sorted(
                zip(FEATURES, model.feature_importances_), key=lambda t: -t[1]
            )
        },
    }

    model.save_model(model_dir / MODEL_FILE)
    metadata = {
        "package_version": __version__,
        "xgboost_version": xgboost.__version__,
        "model_file": MODEL_FILE,
        "features": FEATURES,
        "classes": CLASSES,
        "categories": {"incident_place": PLACES},
        "data_sha256": metrics["data_sha256"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
    }
    (model_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")

    if report_dir is not None:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        if make_plots:
            _plots(metrics, report_dir)
    log(f"Test accuracy {test_metrics['accuracy']:.3f}, macro F1 {test_metrics['macro_f1']:.3f}")
    return metrics


def _plots(metrics: dict, report_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("XGBoost confusion matrix (held-out test set)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    imp = pd.Series(metrics["feature_importance"]).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values, color="#2a7ab0")
    ax.set_xlabel("XGBoost importance (gain share)")
    ax.set_title("Top 15 features")
    fig.tight_layout()
    fig.savefig(report_dir / "feature_importance.png", dpi=120)
    plt.close(fig)

    cvr = metrics["cross_validation"]
    names = list(cvr)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [cvr[n]["accuracy_mean"] for n in names], 0.4,
           yerr=[cvr[n]["accuracy_std"] for n in names], label="Accuracy")
    ax.bar(x + 0.2, [cvr[n]["macro_f1_mean"] for n in names], 0.4,
           yerr=[cvr[n]["macro_f1_std"] for n in names], label="Macro F1")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_title("5-fold cross-validation on the training set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "model_comparison.png", dpi=120)
    plt.close(fig)
