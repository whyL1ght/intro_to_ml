# GradeCast — Team 9 (Grade Predictors)

Streamlit app for the Introduction to Machine Learning final exam.
It predicts a student's final Portuguese grade (G3, 0–20) with our saved Linear Regression Pipeline
(StandardScaler + one-hot encoding + Linear Regression, trained on 519 students, test RMSE 2.86).

## Files

| File | What it does |
| --- | --- |
| `train_model.py` | Trains the model once (same split and preprocessing as Weeks 2–3) and saves `model.joblib` + `meta.json` |
| `core.py` | Column lists, labels, prediction and explanation helpers |
| `app.py` | The web app; it only loads `model.joblib`, it never retrains |
| `requirements.txt` | Libraries for Streamlit Community Cloud |
| `.streamlit/config.toml` | Light theme |

## Run locally

```bash
pip install -r requirements.txt
python train_model.py        # needs student-por.csv in this folder
streamlit run app.py
```
