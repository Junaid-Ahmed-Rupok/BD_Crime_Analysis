import numpy as np
import pandas as pd
import pytest

from bd_crime.data import clean, encode_features, encode_target, load_raw
from bd_crime.schema import CLASSES, FEATURES, PLACES, TARGET


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_sample_data_schema(raw):
    assert len(raw) == 3000
    assert set(FEATURES + [TARGET]) <= set(raw.columns)
    assert set(raw[TARGET]) == set(CLASSES)
    assert set(raw["incident_place"]) <= set(PLACES)


def test_clean_fills_missing_and_drops_duplicates(raw):
    df = raw.head(20).copy()
    df.loc[0, "humidity"] = np.nan
    df.loc[1, "incident_place"] = None
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    df.loc[2, "crime"] = "  Robbery "
    out = clean(df)
    assert len(out) == 20
    assert not out.isna().any().any()
    assert out.loc[2, "crime"] == "robbery"
    assert "incident_district" not in out.columns


def test_clean_rejects_unknown_label(raw):
    df = raw.head(5).copy()
    df.loc[0, "crime"] = "theft"
    with pytest.raises(ValueError, match="Unknown crime labels"):
        clean(df)


def test_encode_features_order_and_places(raw):
    X = encode_features(raw.head(10))
    assert list(X.columns) == FEATURES
    assert X["incident_place"].between(0, len(PLACES) - 1).all()


def test_encode_features_rejects_unknown_place(raw):
    df = raw.head(1).copy()
    df["incident_place"] = "narnia"
    with pytest.raises(ValueError, match="Unknown incident_place"):
        encode_features(df)


def test_encode_features_missing_columns(raw):
    df = raw.head(2).drop(columns=["precip"])
    with pytest.raises(ValueError, match="Missing input features"):
        encode_features(df)
    assert encode_features(df, allow_missing=True)["precip"].isna().all()


def test_encode_target(raw):
    y = encode_target(raw[TARGET].head(50))
    assert y.min() >= 0 and y.max() < len(CLASSES)
