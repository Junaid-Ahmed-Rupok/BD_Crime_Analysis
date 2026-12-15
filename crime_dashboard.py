"""Streamlit dashboard built from the real training results.

Run ``python -m bd_crime train`` first (it writes reports/metrics.json), then:

    streamlit run crime_dashboard.py
"""

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from bd_crime import CrimePredictor
from bd_crime.data import clean, load_raw
from bd_crime.schema import CLASSES, DEFAULT_DATA, FEATURES, REPORT_DIR, TARGET

st.set_page_config(page_title="BD Crime Classification", page_icon="🔍", layout="wide")


@st.cache_data
def load_metrics():
    path = REPORT_DIR / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


@st.cache_data
def load_data():
    return clean(load_raw(DEFAULT_DATA))


@st.cache_resource
def load_predictor():
    return CrimePredictor.load()


metrics = load_metrics()
df = load_data()

st.title("Crime Classification Analysis (Dhaka sample data)")
st.warning(
    "The dataset is a synthetic sample made for demonstration. The scores below show how "
    "the pipeline behaves on that sample; they are not evidence about real crime in Dhaka."
)

if metrics is None:
    st.error("No reports/metrics.json found. Run `python -m bd_crime train` first.")
    st.stop()

test = metrics["test"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Test accuracy", f"{test['accuracy']:.1%}")
c2.metric("Test macro F1", f"{test['macro_f1']:.1%}")
c3.metric("Balanced accuracy", f"{test['balanced_accuracy']:.1%}")
c4.metric("Train accuracy", f"{test['train_accuracy']:.1%}")
st.caption(
    f"XGBoost, {metrics['n_train']} training rows and {metrics['n_test']} held-out test rows "
    f"(stratified split, seed {metrics['seed']})."
)

st.header("Data")
col1, col2 = st.columns(2)
with col1:
    counts = df[TARGET].value_counts().reindex(CLASSES)
    st.plotly_chart(px.bar(x=counts.index, y=counts.values, labels={"x": "Crime type", "y": "Incidents"},
                           title="Incidents per crime type"), width="stretch")
with col2:
    by_place = df.groupby("incident_place").size().sort_values()
    st.plotly_chart(px.bar(x=by_place.values, y=by_place.index, orientation="h",
                           labels={"x": "Incidents", "y": "Place"}, title="Incidents per place"),
                    width="stretch")

st.plotly_chart(px.scatter_map(df, lat="latitude", lon="longitude", color=TARGET, zoom=9.5,
                                  height=450, map_style="open-street-map",
                                  title="Incident locations"), width="stretch")

st.header("Model comparison (5-fold cross-validation on the training set)")
cv = pd.DataFrame(metrics["cross_validation"]).T
cv_long = cv.reset_index().melt(id_vars="index", value_vars=["accuracy_mean", "macro_f1_mean"])
st.plotly_chart(px.bar(cv_long, x="index", y="value", color="variable", barmode="group",
                       labels={"index": "Model", "value": "Score"}, range_y=[0, 1]),
                width="stretch")
st.dataframe(cv.round(3), width="stretch")

st.header("Held-out test results")
col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(px.imshow(metrics["confusion_matrix"], x=CLASSES, y=CLASSES, text_auto=True,
                              labels=dict(x="Predicted", y="Actual", color="Count"),
                              title="Confusion matrix", color_continuous_scale="Blues"),
                    width="stretch")
with col2:
    st.dataframe(pd.DataFrame(metrics["per_class"]).T.round(3), width="stretch")

imp = pd.Series(metrics["feature_importance"]).head(15).sort_values()
st.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h", labels={"x": "Importance", "y": ""},
                       title="Top 15 features (XGBoost importance)"), width="stretch")

st.header("Try a prediction")
row_idx = st.number_input("Start from dataset row", min_value=0, max_value=len(df) - 1, value=0)
row = df.iloc[int(row_idx)][FEATURES].to_dict()
edited = st.data_editor(pd.DataFrame([row]), width="stretch", hide_index=True)
try:
    result = load_predictor().predict_one(edited.iloc[0].to_dict())
    st.success(f"Predicted: **{result['prediction']}** ({result['confidence']:.1%} confidence). "
               f"Actual label for this row: {df.iloc[int(row_idx)][TARGET]}.")
    st.bar_chart(pd.Series(result["probabilities"]))
except ValueError as exc:
    st.error(str(exc))
