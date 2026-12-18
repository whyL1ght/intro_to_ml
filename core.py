"""Shared definitions and helper maths for the app (no Streamlit here)."""
import numpy as np
import pandas as pd

NUM_COLS = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
            "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]
CAT_COLS = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
            "guardian", "schoolsup", "famsup", "paid", "activities", "nursery",
            "higher", "internet", "romantic"]
FEATURES = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
            "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
            "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
            "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]

# Plain-English names, used in the app and in the explanation
LABELS = {
    "school": "School", "sex": "Sex", "age": "Age", "address": "Home area",
    "famsize": "Family size", "Pstatus": "Parents live together", "Medu": "Mother's education",
    "Fedu": "Father's education", "Mjob": "Mother's job", "Fjob": "Father's job",
    "reason": "Reason for this school", "guardian": "Guardian", "traveltime": "Travel time",
    "studytime": "Weekly study time", "failures": "Past class failures",
    "schoolsup": "Extra school support", "famsup": "Family study support",
    "paid": "Paid extra classes", "activities": "Extra-curricular activities",
    "nursery": "Attended nursery", "higher": "Wants higher education",
    "internet": "Internet at home", "romantic": "In a relationship",
    "famrel": "Family relationship", "freetime": "Free time", "goout": "Going out with friends",
    "Dalc": "Weekday alcohol", "Walc": "Weekend alcohol", "health": "Health",
    "absences": "School absences",
}

# Options exactly as they are coded in student-por.csv
OPTIONS = {
    "school": {"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"},
    "sex": {"F": "Female", "M": "Male"},
    "address": {"U": "Urban", "R": "Rural"},
    "famsize": {"LE3": "3 or fewer", "GT3": "More than 3"},
    "Pstatus": {"T": "Together", "A": "Apart"},
    "Mjob": {"teacher": "Teacher", "health": "Health care", "services": "Civil services",
             "at_home": "At home", "other": "Other"},
    "Fjob": {"teacher": "Teacher", "health": "Health care", "services": "Civil services",
             "at_home": "At home", "other": "Other"},
    "reason": {"home": "Close to home", "reputation": "School reputation",
               "course": "Course preference", "other": "Other"},
    "guardian": {"mother": "Mother", "father": "Father", "other": "Other"},
}
for _c in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]:
    OPTIONS[_c] = {"yes": "Yes", "no": "No"}

SCALES = {
    "Medu": ["None", "Primary (4th grade)", "5th–9th grade", "Secondary", "Higher education"],
    "Fedu": ["None", "Primary (4th grade)", "5th–9th grade", "Secondary", "Higher education"],
    "traveltime": [None, "< 15 min", "15–30 min", "30–60 min", "> 1 hour"],
    "studytime": [None, "< 2 hours", "2–5 hours", "5–10 hours", "> 10 hours"],
    "failures": ["0", "1", "2", "3 or more"],
}

# Portuguese 0–20 scale bands (as used in the dataset's paper)
BANDS = [
    (0, 9.5, "Fail", "#E53935"),
    (9.5, 13.5, "Sufficient", "#F5A524"),
    (13.5, 15.5, "Good", "#7CC242"),
    (15.5, 17.5, "Very good", "#16A34A"),
    (17.5, 20.01, "Excellent", "#0B7A5A"),
]


def band_of(grade):
    for lo, hi, name, color in BANDS:
        if lo <= grade < hi:
            return name, color
    return BANDS[-1][2], BANDS[-1][3]


def to_frame(values):
    """One student's answers -> one-row DataFrame in the training column order."""
    return pd.DataFrame([{c: values[c] for c in FEATURES}])


def predict(model, values):
    raw = float(model.predict(to_frame(values))[0])
    return raw, float(min(20.0, max(0.0, raw)))


def contributions(model, meta, values):
    """
    Linear Regression: prediction = average prediction + sum(coef * (x - mean x)).
    Returns {original feature: grade points} and the average-student prediction.
    """
    pre = model.named_steps["preprocess"]
    lr = model.named_steps["model"]
    xt = pre.transform(to_frame(values))
    xt = xt.toarray() if hasattr(xt, "toarray") else np.asarray(xt)
    xt = xt[0]
    means = np.asarray(meta["feature_means"])
    names = meta["feature_names"]
    parts = lr.coef_ * (xt - means)
    base = float(lr.intercept_ + lr.coef_ @ means)
    out = {c: 0.0 for c in FEATURES}
    for name, p in zip(names, parts):
        kind, rest = name.split("__", 1)
        if kind == "num":
            out[rest] += float(p)
        else:
            col = next(c for c in CAT_COLS if rest.startswith(c + "_"))
            out[col] += float(p)
    return out, base
