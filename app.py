"""Flask web app and JSON API for the crime classifier.

Run:  python app.py            (http://127.0.0.1:5000)

Routes
------
GET  /              HTML form with one field per input feature
POST /predict       form submit; shows the predicted crime type and class probabilities
POST /api/predict   JSON API. Body: one object, or {"rows": [objects]}.
                    Each object holds the raw input features (see `python -m bd_crime features`).
                    Add "allow_missing": true to the body to predict with some features absent.
                    Response for one object:
                      {"prediction": "assault", "confidence": 0.98,
                       "probabilities": {"murder": 0.0, ...}, "missing_features": []}
                    Response for "rows": {"predictions": [ {...}, ... ]}
                    Bad input returns HTTP 400 with {"error": "..."}.
GET  /api/health    {"status": "ok", "classes": [...], "features": [...]}
"""

import os

from flask import Flask, jsonify, render_template, request

from bd_crime import CrimePredictor
from bd_crime.schema import CATEGORICAL, FEATURE_DESCRIPTIONS

predictor = CrimePredictor.load()
app = Flask(__name__)


def _form_fields():
    return [
        {
            "name": f,
            "description": FEATURE_DESCRIPTIONS.get(f, ""),
            "options": CATEGORICAL.get(f),
        }
        for f in predictor.features
    ]


@app.route("/")
def home():
    return render_template("index.html", fields=_form_fields(), values={})


@app.route("/predict", methods=["POST"])
def predict():
    values = request.form.to_dict()
    try:
        result = predictor.predict_one(values)
        error = None
    except ValueError as exc:
        result, error = None, str(exc)
    return render_template("index.html", fields=_form_fields(), values=values,
                           result=result, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Send a JSON object."), 400
    allow_missing = bool(body.pop("allow_missing", False))
    try:
        if "rows" in body:
            rows = body["rows"]
            if not isinstance(rows, list) or not rows:
                return jsonify(error='"rows" must be a non-empty list of objects.'), 400
            out = predictor.predict_batch(rows, allow_missing=allow_missing)
            return jsonify(predictions=out.to_dict(orient="records"))
        return jsonify(predictor.predict_one(body, allow_missing=allow_missing))
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400


@app.route("/api/health")
def health():
    return jsonify(status="ok", classes=predictor.classes, features=predictor.features)


if __name__ == "__main__":
    # Debug mode is off by default; set FLASK_DEBUG=1 for local development only.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG") == "1")
