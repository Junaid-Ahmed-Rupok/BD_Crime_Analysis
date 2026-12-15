---
name: bd-crime-classifier
description: Classify a reported incident in the Dhaka area into one of six crime types (murder, rape, assault, body found, kidnap, robbery) from its time, place, weather and neighbourhood features, using the BD_Crime_Analysis model. Use for demonstrations, teaching and testing machine learning pipelines. The model was trained on synthetic sample data and must not be used for real policing or decisions about people.
---

<!--
DRAFT. Not published or listed anywhere. A possible agent skill description for
this repository, written in the common SKILL.md format (YAML front matter plus
instructions). Check the marketplace's own format and rules before any listing.
-->



# BD crime-type classifier (draft)

## What this skill does

Runs the trained XGBoost model from the BD_Crime_Analysis repository on one or more incidents and returns the predicted crime type with class probabilities. It can also retrain the model on a CSV with the same columns and report honest evaluation metrics.

## Before you use it

- The bundled data is a **synthetic sample**. Say so whenever you report a prediction or a score.
- Do not use predictions to make or support decisions about real people, places or police deployment.
- `incident_place` must be one of the 18 places listed by `python -m bd_crime features`.

## Setup

```bash
pip install -r requirements.txt
```

## Commands

| Task | Command |
|---|---|
| List the input features | `python -m bd_crime features` |
| Show an example input | `python -m bd_crime example` |
| Predict one incident | `python -m bd_crime predict --json '{"incident_month": 7, ...}'` |
| Predict from a JSON file (object or list) | `python -m bd_crime predict --json-file incidents.json` |
| Predict a CSV of incidents | `python -m bd_crime predict --csv in.csv --out out.csv` |
| Retrain and evaluate | `python -m bd_crime train --data data.csv` |

Add `--allow-missing` when some features are unknown. The output then lists them under `missing_features`; tell the user that the prediction is less reliable.

## Output

```json
{"prediction": "assault", "confidence": 0.98,
 "probabilities": {"murder": 0.0, "rape": 0.0, "assault": 0.98, "bodyfound": 0.0, "kidnap": 0.01, "robbery": 0.01},
 "missing_features": []}
```

Errors (unknown place, missing or non-numeric feature) exit with code 2 and print `Error: ...` on standard error.

## Reported performance (synthetic sample, held-out test set of 600 rows)

Accuracy 0.925, macro F1 0.912. Source: `reports/metrics.json`.
