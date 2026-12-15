import json

from bd_crime.schema import MODEL_DIR, REPORT_DIR
from bd_crime.train import train_and_evaluate


def test_training_is_reproducible(tmp_path):
    m1 = train_and_evaluate(model_dir=tmp_path / "a", report_dir=None, make_plots=False, verbose=False)
    m2 = train_and_evaluate(model_dir=tmp_path / "b", report_dir=None, make_plots=False, verbose=False)
    assert m1["test"] == m2["test"]
    assert (tmp_path / "a" / "xgb_model.json").read_bytes() == (tmp_path / "b" / "xgb_model.json").read_bytes()


def test_committed_reports_match_training(tmp_path):
    fresh = train_and_evaluate(model_dir=tmp_path, report_dir=None, make_plots=False, verbose=False)
    saved = json.loads((REPORT_DIR / "metrics.json").read_text())
    assert abs(saved["test"]["accuracy"] - fresh["test"]["accuracy"]) < 0.02
    assert saved["data_sha256"] == fresh["data_sha256"]
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    assert meta["data_sha256"] == fresh["data_sha256"]
