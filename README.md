# BD Crime Analysis: Crime-Type Classification for Dhaka

![Tests](https://github.com/Junaid-Ahmed-Rupok/BD_Crime_Analysis/actions/workflows/tests.yml/badge.svg)

A reproducible machine learning pipeline that classifies a reported incident in the Dhaka area into one of six crime types (**murder, rape, assault, body found, kidnap, robbery**) from its time, place, weather and neighbourhood features. It includes:

- a small Python package (`bd_crime`) with cleaning, training, evaluation and prediction,
- a command line interface (CLI) for single and batch predictions,
- a Flask web app with an HTML form and a JSON API,
- a Streamlit dashboard built from the real training results,
- tests and a GitHub Actions check.

> **Important: the data is a synthetic sample.** The 3,000 incidents in `data/bd_crime_sample.csv` were generated for demonstration. See [About the data](#about-the-data) for the evidence. The scores below describe how the pipeline performs on this sample, not how well crime can be predicted in Dhaka. Do not use this model for real policing or for decisions about people.

![Model comparison](reports/model_comparison.png)

---

## Results

All numbers come from `python -m bd_crime train` and are saved in [`reports/metrics.json`](reports/metrics.json). The data is split once into 80% training (2,400 rows) and 20% held-out test (600 rows), stratified by class, seed 42. Models are compared with stratified 5-fold cross-validation on the training part only; the test set is used once, for the final model.

**Cross-validation (training part, mean ± standard deviation)**

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | 0.299 ± 0.001 | 0.077 ± 0.000 |
| Logistic regression | 0.867 ± 0.008 | 0.861 ± 0.009 |
| AdaBoost | 0.705 ± 0.023 | 0.631 ± 0.040 |
| **XGBoost** | **0.929 ± 0.010** | **0.922 ± 0.011** |

**Held-out test set (XGBoost, 600 rows)**

| Metric | Score |
|---|---|
| Accuracy | 0.925 |
| Macro F1 | 0.912 |
| Balanced accuracy | 0.911 |
| Weighted F1 | 0.925 |
| Training accuracy | 1.000 |

| Class | F1 | Test rows |
|---|---|---|
| murder | 0.924 | 60 |
| rape | 0.871 | 72 |
| assault | 0.959 | 150 |
| bodyfound | 0.917 | 49 |
| kidnap | 0.838 | 89 |
| robbery | 0.964 | 180 |

![Confusion matrix](reports/confusion_matrix.png)
![Feature importance](reports/feature_importance.png)

Most confusion is between **rape** and **kidnap**. Training accuracy is 100% against 92.5% on the test set, so the model fits the training data more closely than it generalises.

Earlier versions of this README reported 0.93 for every XGBoost metric and 0.73 for AdaBoost. The accuracy figures are close to what this pipeline reproduces; the numbers above replace them because they come from a stratified split, cross-validation on the training data only, and macro-averaged scores that weigh rare classes equally.

---

## About the data

`data/bd_crime_sample.csv` holds 3,000 incidents and 37 columns: the `crime` label, time (`incident_month`, `incident_week`, `incident_weekday`, `weekend`, `part_of_the_day`, `season`), place (`latitude`, `longitude`, `incident_place` across 18 areas of Dhaka), weather (temperatures, `weather_code`, precipitation, humidity, visibility, cloud cover, heat index) and neighbourhood features (population, households, literacy rate, and counts of schools, colleges, parks, police stations and other facilities). Run `python -m bd_crime features` for the full list.

Class counts: robbery 898, assault 752, kidnap 446, rape 360, murder 301, body found 243.

The data appears to be **synthetic** rather than real incident records:

- **Neighbourhood figures change from row to row inside one area.** Real census values (population, households, number of schools) would be the same for every incident in the same area. Here, for example, the 128 incidents in Aftabnagar have 128 different population totals.
- **Weather almost decides the crime type.** Every incident with weather code 356 is an assault; codes 308, 359 and 386 are almost only murder or body found; codes 113 and 116 are almost only rape or robbery. Real crime does not depend on the weather this strongly.
- **Weather code and part of the day alone reach 78% test accuracy** with XGBoost (against a 30% majority baseline), which fits a generated pattern rather than real-world noise.
- `incident_district` and `incident_division` are always "dhaka", so the pipeline drops them.

The data is internally consistent (temperatures are ordered, total population equals male plus female, weeks match months), and there are no duplicate rows. Checks for leakage found no column derived from the label.

The original raw CSV was not in the repository; this CSV was rebuilt from the cleaned data the project shipped (`df.pkl`), with place names and labels restored as text.

---

## Installation

```bash
git clone https://github.com/Junaid-Ahmed-Rupok/BD_Crime_Analysis.git
cd BD_Crime_Analysis
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

Python 3.10 or newer.

## Usage

### Train and evaluate

```bash
python -m bd_crime train                  # uses data/bd_crime_sample.csv
python -m bd_crime train --data my.csv    # any CSV with the same columns
```

This writes `models/xgb_model.json`, `models/metadata.json`, `reports/metrics.json` and the plots in `reports/`. Every step is seeded, so the same data gives the same model and the same numbers. (`python training.py` and `python cleaning.py` still work and call the same code.)

### Predict from the command line

```bash
python -m bd_crime features                       # list the 34 input features
python -m bd_crime example > incident.json        # one example input
python -m bd_crime predict --json-file incident.json
python -m bd_crime predict --csv incidents.csv --out predictions.csv
```

Single prediction output:

```json
{
  "prediction": "kidnap",
  "confidence": 0.9999,
  "probabilities": {"murder": 0.0, "rape": 0.0, "assault": 0.0, "bodyfound": 0.0, "kidnap": 0.9999, "robbery": 0.0},
  "missing_features": []
}
```

Batch output is a CSV with `prediction`, `confidence` and one `prob_<class>` column per class, in input order. By default every feature is required; add `--allow-missing` to predict with some features absent (they are treated as missing values, which makes predictions less reliable, and are listed in `missing_features`).

### Predict from Python

```python
from bd_crime import CrimePredictor

predictor = CrimePredictor.load()
predictor.predict_one({"incident_month": 7, "incident_place": "badda", ...})
predictor.predict_batch(dataframe_or_list_of_dicts)
```

### Web app and JSON API (Flask)

```bash
python app.py        # http://127.0.0.1:5000
```

| Route | Method | Input | Output |
|---|---|---|---|
| `/` | GET | | HTML form with one field per feature |
| `/predict` | POST | form fields | page with the predicted type and class probabilities |
| `/api/predict` | POST | JSON object with the features, or `{"rows": [...]}`; optional `"allow_missing": true` | the single-prediction JSON above, or `{"predictions": [...]}` |
| `/api/health` | GET | | `{"status": "ok", "classes": [...], "features": [...]}` |

Invalid input (unknown place, missing or non-numeric feature) returns HTTP 400 with `{"error": "..."}`. Debug mode is off unless you set `FLASK_DEBUG=1`.

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
     -H "Content-Type: application/json" -d @incident.json
```

### Dashboard (Streamlit)

```bash
streamlit run crime_dashboard.py
```

Shows the class balance, incidents per area, a map of incident locations, the cross-validation comparison, the test confusion matrix and per-class scores, feature importance, and a panel to edit an incident and predict it. Everything is read from `reports/metrics.json` and the data file.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

---

## Project structure

```
BD_Crime_Analysis/
├── bd_crime/                 # the package
│   ├── schema.py             # features, classes, place list
│   ├── data.py               # loading, cleaning, encoding
│   ├── train.py              # model comparison, evaluation, saving
│   ├── predict.py            # CrimePredictor (single and batch)
│   └── __main__.py           # CLI
├── data/bd_crime_sample.csv  # synthetic sample data
├── models/                   # saved XGBoost model (JSON) and metadata
├── reports/                  # metrics.json and plots
├── templates/index.html      # Flask page
├── app.py                    # Flask app and JSON API
├── crime_dashboard.py        # Streamlit dashboard
├── cleaning.py, training.py  # small wrappers kept for older instructions
├── tests/                    # pytest suite
├── agent-skill/              # DRAFT agent skill description (not published)
├── requirements.txt
└── requirements-dev.txt
```

The model is stored in XGBoost's own JSON format rather than as a pickle, so loading it never runs code from a file and does not depend on matching scikit-learn versions.

## Limitations

- **Synthetic data.** The model has learned the rules used to generate the sample. Its scores say nothing about real crime patterns.
- **Area features vary inside one area**, unlike real census data, so the model cannot be used with real area statistics without retraining on real data.
- **One city, 18 areas.** Places outside the list are rejected.
- **The model fits the training data fully** (100% training accuracy), so expect lower scores on new data.
- **No fairness or bias audit** is included for this dataset. Crime prediction tools can reinforce existing biases in how incidents are recorded and policed; treat any real-world use with great care.

## Future work

- Train and evaluate on a real, documented crime dataset for Bangladesh.
- Calibrate the predicted probabilities and report calibration error.
- Add a fairness audit across areas.
- Deploy the Flask API on a cloud platform.

## About the developer

<div align="center">
<img src="https://avatars.githubusercontent.com/Junaid-Ahmed-Rupok" width="100" style="border-radius:50%"/>

### Sarder Junaid Ahmed
**Data Scientist & Machine Learning Engineer**

*Transforming complex data into strategic decisions through rigorous statistical modeling and production-ready machine learning systems.*

[![GitHub](https://img.shields.io/badge/GitHub-Junaid--Ahmed--Rupok-181717?logo=github)](https://github.com/Junaid-Ahmed-Rupok)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Sarder%20Junaid%20Ahmed-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/sarder-junaid-ahmed-059b68240/)
[![Portfolio](https://img.shields.io/badge/Portfolio-junaid--ahmed--rupok.github.io-1E88E5?logo=githubpages&logoColor=white)](https://junaid-ahmed-rupok.github.io/__portfolio__Yes/)
[![Email](https://img.shields.io/badge/Email-junaidahmedrupok%40gmail.com-EA4335?logo=gmail&logoColor=white)](mailto:junaidahmedrupok@gmail.com)
</div>

**Specializations:** Statistical ML · Causal Inference · Trustworthy AI · Fairness-Aware ML · RAG Systems

**Selected Research:**
- 📄 **Ahmed, S.J.** et al. (2026). *Machine Learning for Crime Classification: A Fairness-Aware Approach to Class Imbalance.* Journal of Machine Learning and Applications, 2(1), 9–17. [DOI: 10.61577/jmla.2026.100002](https://doi.org/10.61577/jmla.2026.100002)
- 📄 **Ahmed, S.J.** et al. (2026). *Machine Learning for Crime Classification: A Fairness-Aware Approach to Class Imbalance.* IEEE SPICSCON 2026, BAUET, Bangladesh (Aug 13–14, 2026). **Accepted for Presentation** — IEEE Xplore.
- 📄 **Ahmed, S.J.** et al. (2026). *CF-EGAT: A Causal Fairness-Aware Equity Graph Attention Network for Country-Level Environmental Livability Classification.* SPECTRA 2026. 🏆 **1st Best Paper Award**
- 📄 **Ahmed, S.J.** (2025). *Multi-Dimensional Statistical Similarity for Governance Classification: Beyond Arbitrary Thresholds.* APMEE 2025. 🏆 **Best Research Paper Award**
- 📄 **Ahmed, S.J.** (2026). *DeepEnMap: Ordinal-Aware Multi-Modal Deep Learning for Energy Poverty Risk Mapping.* IEMIS 2026, University of British Columbia, Vancouver, Canada (Aug 10–12, 2026). **Accepted for Presentation** — Springer LNNS Series (Scopus, EI-Compendex, DBLP, ISI Proceedings).
- 📄 **Ahmed, S.J.** (2026). *Density-Decoupled, Mask-Ablated Segmentation-Guided Diffusion for Controllable Mammography Synthesis: A Preliminary Study.* IEMIS 2026, University of British Columbia, Vancouver, Canada (Aug 10–12, 2026). **Accepted for Presentation** — Springer LNNS Series (Scopus, EI-Compendex, DBLP, ISI Proceedings).
- 📄 **Ahmed, S.J.**, Islam Nahian, M.T., & Kwoshik, M.H.R. (2026). *Environmental Livability Assessment via Adaptive Bootstrap-Retrained SHAP and Statistically-Constrained Pareto Counterfactuals: A Cross-National Analysis.* IEEE SPICSCON 2026, BAUET, Bangladesh (Aug 13–14, 2026). **Accepted for Presentation** — IEEE Xplore.
- 📄 **Ahmed, S.J.** (2026). *DemocracyGuard: Testing a Divergence-Index Reconciliation of Subjective and Objective Democracy Indicators for Forecasting Adverse Regime Transitions.* **Under Review**, Transactions on Machine Learning Research (TMLR) — Q1, Top-Tier Journal.
- 📄 **Ahmed, S.J.** (2026). *FAI: Feature-Wise Adaptive Imputation via Downstream-Aware Method Selection.* **Under Review**, ICISET 2026 (IEEE Xplore).

**Other Deployed Projects:**
- 🔬 [ReproHub](https://reproapp-8jb7vbhnqyltxq23bsr8xn.streamlit.app/) — Automated research reproducibility platform with composite scoring across 11 statistical tests
- 📊 [StatsPro](https://statistical-analysis-app-7axetqtx75ncuu7fr8irxj.streamlit.app/) — AI-powered statistical analysis platform with automated CSV-to-report workflows

**Honors:**
🏆 1st Best Paper — SPECTRA 2026 &nbsp;·&nbsp;
🏆 Best Research Paper — APMEE 2025 &nbsp;·&nbsp;
🎖️ Esteemed Alumni Award — YLRL RUET 2024 &nbsp;·&nbsp;
⭐ Perfect GPA 5.00/5.00 — SSC & HSC &nbsp;·&nbsp;
🎓 National Merit Scholarship — 2009 & 2013

## License
MIT License

## Acknowledgements
- Scikit-learn
- XGBoost
- Streamlit
- Flask
- Plotly
