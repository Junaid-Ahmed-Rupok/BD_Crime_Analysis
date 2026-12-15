import pytest

from bd_crime import CrimePredictor
from bd_crime.data import load_raw
from bd_crime.schema import CLASSES, FEATURES


@pytest.fixture(scope="module")
def predictor():
    return CrimePredictor.load()


@pytest.fixture(scope="module")
def rows():
    return load_raw().head(25)


def test_predict_one(predictor, rows):
    r = predictor.predict_one(rows.iloc[0][FEATURES].to_dict())
    assert r["prediction"] in CLASSES
    assert set(r["probabilities"]) == set(CLASSES)
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-2
    assert r["missing_features"] == []


def test_predict_batch_matches_one(predictor, rows):
    batch = predictor.predict_batch(rows)
    assert len(batch) == len(rows)
    one = predictor.predict_one(rows.iloc[3][FEATURES].to_dict())
    assert batch.iloc[3]["prediction"] == one["prediction"]


def test_saved_model_is_accurate_on_sample(predictor):
    df = load_raw()
    pred = predictor.predict_batch(df)["prediction"]
    # Includes training rows, so this is a sanity check, not a test score.
    assert (pred == df["crime"]).mean() > 0.9


def test_missing_features_need_opt_in(predictor, rows):
    row = rows.iloc[0][FEATURES].to_dict()
    del row["weather_code"]
    with pytest.raises(ValueError):
        predictor.predict_one(row)
    r = predictor.predict_one(row, allow_missing=True)
    assert r["missing_features"] == ["weather_code"]


def test_metadata_matches_schema(predictor):
    assert predictor.features == FEATURES
    assert predictor.classes == CLASSES
