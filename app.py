"""
GradeCast — Team 9 final exam app.
Predicts a Portuguese student's final grade (G3, 0–20) with our saved Linear Regression model.
The app only LOADS model.joblib; it never retrains.

Run locally:  streamlit run app.py
"""
import base64
import json
import math

import joblib
import streamlit as st

from core import (BANDS, CAT_COLS, FEATURES, LABELS, NUM_COLS, OPTIONS, SCALES,
                  band_of, contributions, predict)

st.set_page_config(page_title="GradeCast · Team 9", layout="wide")


# ---------------------------------------------------------------- model
@st.cache_resource
def load_model():
    model = joblib.load("model.joblib")
    with open("meta.json") as f:
        meta = json.load(f)
    return model, meta


model, META = load_model()
RMSE = META["test_rmse"]
TYPICAL = META["typical"]

# ---------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root { --g900:#0B4F35; --g800:#0F6B46; --g600:#16A34A; --mint:#E6F6EE; --ink:#0F2A22; --muted:#5E7A6E; --line:#E3EEE8;
        --red:#E53935; --amber:#F5A524; --blue:#1E9BE9; --purple:#7C3AED; --shadow:0 14px 34px -16px rgba(11,79,53,.35); }
html, body, [class*="css"], .stMarkdown, p, label, span, div, button, input { font-family: 'Plus Jakarta Sans', sans-serif; }
.stApp { background: radial-gradient(900px 520px at 12% -5%, #E9FFF3 0%, transparent 60%), linear-gradient(135deg, #B9F2D3 0%, #5FD3A0 50%, #2FB383 100%); color: var(--ink); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu { display: none !important; }
.block-container { background: rgba(255,255,255,.30); border: 1px solid rgba(255,255,255,.6); backdrop-filter: blur(10px); border-radius: 40px;
                   max-width: 1320px !important; width: calc(100% - 2rem) !important; margin: 1rem auto !important; padding: 1.8rem 2.4rem 1.8rem !important; }
label, [data-testid="stWidgetLabel"] p { color: var(--ink) !important; font-weight: 600; font-size: .88rem; }

/* top bar */
.gc-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.4rem; }
.gc-logo { display: flex; align-items: center; gap: .6rem; font-weight: 800; font-size: 1.15rem; letter-spacing: -0.02em; color: var(--g900); }
.gc-nav { display: flex; gap: .4rem; background: rgba(255,255,255,.7); padding: .3rem; border-radius: 999px; }
.gc-nav span { padding: .4rem 1rem; border-radius: 999px; font-size: .8rem; font-weight: 600; color: var(--g800); }
.gc-live { background: #fff; border-radius: 999px; padding: .45rem 1rem; font-size: .8rem; font-weight: 600; color: var(--muted); box-shadow: var(--shadow); }
.gc-live b { color: var(--g600); font-weight: 800; }

/* hero */
.gc-title { font-weight: 800; font-size: clamp(2.6rem, 4.8vw, 4.6rem); line-height: 1.04; letter-spacing: -0.04em; color: var(--ink); white-space: nowrap; }
.gc-title em { font-style: normal; color: var(--g600); }
.gc-bar { width: 64px; height: 4px; border-radius: 4px; background: var(--g600); margin: 1rem 0 0; }
.gc-lead { color: #2F4D41; font-size: 1.02rem; max-width: 430px; line-height: 1.6; font-weight: 500; }
.gc-lead b { color: var(--ink); font-weight: 700; }

/* stat cards */
.gc-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1.6rem 0 1.4rem; }
.gc-stat { position: relative; background: #fff; border-radius: 24px; padding: 1.1rem 1.2rem; box-shadow: var(--shadow); }
.gc-stat b { display: block; font-weight: 800; font-size: 2rem; letter-spacing: -0.03em; line-height: 1.1; }
.gc-stat span { display: block; color: var(--muted); font-size: .8rem; font-weight: 500; margin-top: .45rem; line-height: 1.35; }

/* headings */
.gc-h { font-weight: 800; font-size: 1.35rem; letter-spacing: -0.02em; color: var(--ink); margin: 0 0 .2rem; display: flex; align-items: center; gap: .6rem; }
.gc-step { display: inline-flex; align-items: center; justify-content: center; width: 1.7rem; height: 1.7rem; border-radius: 9px; background: var(--mint); color: var(--g800); font-size: .78rem; font-weight: 800; }
.gc-sub { color: var(--muted); font-size: .88rem; margin-bottom: .9rem; font-weight: 500; }

/* white panels */
[data-testid="stColumn"]:has(.gc-formmark) { background: #fff; border-radius: 30px; padding: 1.6rem 1.7rem 1.4rem; box-shadow: var(--shadow); }
.st-key-explain { background: #fff; border: none !important; border-radius: 30px; padding: 1.3rem 1.5rem !important; box-shadow: var(--shadow); }

/* widgets */
/* tabs: segmented pill control (works for old baseweb and new react-aria tabs) */
[data-testid="stTabs"] [role="tablist"] { display: inline-flex; gap: .2rem; width: fit-content; height: auto; padding: .25rem; background: #fff; border: 1px solid var(--line);
                                          border-radius: 999px; box-shadow: 0 2px 8px -4px rgba(11,79,53,.2); overflow: visible; }
[data-testid="stTabs"] [role="tablist"]::before, [data-testid="stTabs"] [role="tablist"]::after { display: none !important; }
[data-testid="stTabs"] [role="tab"] { background: transparent; border: none; border-radius: 999px; padding: .45rem 1.1rem !important; height: auto; margin: 0; color: var(--g800);
                                      transition: background-color .25s ease, color .25s ease, box-shadow .25s ease; cursor: pointer; }
[data-testid="stTabs"] [role="tab"] p { font-weight: 600; font-size: .85rem; color: inherit; margin: 0; white-space: nowrap; }
[data-testid="stTabs"] [role="tab"]:hover { background: var(--mint); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: var(--g900) !important; color: #fff !important; box-shadow: 0 4px 12px -4px rgba(11,79,53,.55); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #fff; }
[data-testid="stTabs"] [role="tab"]::before, [data-testid="stTabs"] [role="tab"]::after,
[data-testid="stTabs"] .react-aria-SelectionIndicator, [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
div.stButton > button { border-radius: 999px; font-weight: 600; font-size: .82rem; padding: .45rem .5rem; white-space: nowrap; border: 1.5px solid transparent; }
div.stButton > button [data-testid="stMarkdownContainer"] { overflow: visible !important; text-overflow: clip !important; }
div.stButton > button p { font-size: .82rem; font-weight: 600; }
div.st-key-ex_steady button { background: #DDF6E6 !important; color: #15803D !important; }
div.st-key-ex_risk button { background: #FDE3E1 !important; color: #C62828 !important; }
div.st-key-ex_typ button { background: #FEF0D0 !important; color: #A16207 !important; }
div.stButton > button:hover { background: var(--g900) !important; color: #fff !important; }
[data-testid="stRadio"] [role="radiogroup"] { gap: .9rem; }
[data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="group"], [data-testid="stNumberInput"] > div > div { background: #F2F7F4 !important; border: none !important; border-radius: 12px; }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: #DDE8E2; }

div.st-key-predict button { background: var(--g900) !important; color: #fff !important; font-size: 1rem; padding: .85rem 1rem; box-shadow: 0 12px 26px -12px rgba(11,79,53,.7); }
div.st-key-predict button p { font-size: 1rem; font-weight: 700; }
div.st-key-predict button:hover { background: var(--g800) !important; }
.gc-empty { text-align: center; padding: 3rem 1.5rem; }
.gc-dash { font-size: 4rem; font-weight: 800; color: #C5D9CE; line-height: 1; }
.gc-empty-t { font-weight: 800; font-size: 1.2rem; margin-top: .8rem; }
.gc-empty-s { color: var(--muted); font-size: .9rem; margin-top: .4rem; line-height: 1.5; }
.gc-stale { background: #FFF4D6; color: #7A5A00; border-radius: 16px; padding: .7rem 1rem; font-size: .84rem; margin: -.2rem 0 1rem; font-weight: 500; }

/* result panel */
[data-testid="stColumn"]:has(.gc-sticky) { position: sticky; top: 1rem; align-self: flex-start; }
[data-testid="stHorizontalBlock"]:has(.gc-sticky) { align-items: flex-start; }

/* prediction card */
.gc-card { background: #fff; border-radius: 30px; padding: 1.3rem 1.5rem 1.4rem; margin-bottom: 1rem; box-shadow: var(--shadow); }
.gc-card-top { display: flex; justify-content: space-between; align-items: center; font-weight: 700; font-size: 1rem; }
.gc-tag { padding: .28rem .85rem; border-radius: 999px; font-weight: 700; font-size: .78rem; }
.gc-gwrap { position: relative; width: 100%; max-width: 330px; margin: .6rem auto 0; }
.gc-gwrap img { width: 100%; height: auto; display: block; }
.gc-gnum { position: absolute; left: 0; right: 0; bottom: 4%; text-align: center; font-weight: 800; font-size: 3.6rem; letter-spacing: -0.04em; line-height: 1; }
.gc-gnum small { font-size: 1.1rem; color: var(--muted); font-weight: 600; letter-spacing: 0; margin-left: .25rem; }
.gc-mini { display: grid; grid-template-columns: 1fr 1fr; gap: .6rem; margin-top: 1rem; }
.gc-mini div { background: #F1F8F4; border-radius: 16px; padding: .7rem .9rem; font-size: .76rem; color: var(--muted); font-weight: 500; }
.gc-mini b { display: block; font-size: 1.15rem; color: var(--ink); font-weight: 800; margin-top: 2px; }
.gc-clamp { color: var(--muted); font-size: .76rem; margin-top: .7rem; }

/* explanation rows */
.gc-row { display: grid; grid-template-columns: minmax(110px, 170px) 1fr 54px; align-items: center; gap: 10px; margin: 10px 0; font-size: .88rem; font-weight: 500; }
.gc-track { position: relative; height: 12px; background: #EDF3F0; border-radius: 999px; overflow: hidden; }
.gc-track i { position: absolute; top: 0; bottom: 0; border-radius: 999px; }
.gc-track u { position: absolute; left: 50%; top: 0; bottom: 0; width: 1.5px; background: #B9C9C1; }
.gc-row .v { text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }
.gc-math { color: var(--muted); font-size: .8rem; margin-top: .9rem; line-height: 1.55; font-weight: 500; }
.gc-math b { color: var(--ink); }

/* what-if */
.gc-wh { font-weight: 700; font-size: .9rem; margin: .6rem 0 .45rem; }
.gc-wrow { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: .7rem; }
.gc-cell { background: #F1F8F4; border-radius: 18px; padding: .7rem .4rem; text-align: center; }
.gc-cell.on { background: var(--g900); color: #fff; }
.gc-cell .g { font-weight: 800; font-size: 1.5rem; letter-spacing: -0.03em; }
.gc-cell .k { color: var(--muted); font-size: .72rem; margin-top: 2px; font-weight: 500; }
.gc-cell.on .k { color: #BFE6D2; }

/* footer */
.gc-foot { display: flex; justify-content: space-between; gap: 2rem; margin-top: 1.4rem; background: rgba(255,255,255,.7); border-radius: 24px; padding: 1.1rem 1.5rem;
           font-size: .8rem; line-height: 1.6; color: #35544a; font-weight: 500; }
.gc-foot > div:first-child { max-width: 62%; } .gc-foot > div:last-child { text-align: right; }
.gc-foot b { color: var(--g800); font-weight: 800; }

@media (max-width: 900px) {
  .block-container { padding: 1.2rem 1rem !important; border-radius: 28px; }
  .gc-title { font-size: 2.6rem; white-space: normal; } .gc-nav { display: none; }
  .gc-stats { grid-template-columns: repeat(2, 1fr); } .gc-foot { flex-direction: column; } .gc-foot > div { max-width: 100% !important; text-align: left !important; }
  [data-testid="stColumn"]:has(.gc-sticky) { position: static; }
}
@media (max-width: 640px) {
  .block-container { width: calc(100% - .8rem) !important; margin: .4rem auto !important; padding: .9rem .5rem !important; border-radius: 22px; }
  [data-testid="stColumn"]:has(.gc-formmark) { padding: 1.1rem .9rem 1rem; border-radius: 22px; }
  .st-key-explain { padding: .2rem; }
  [data-testid="stTabs"] [role="tablist"] { display: flex; width: 100%; box-sizing: border-box; }
  [data-testid="stTabs"] [role="tab"] { flex: 1 1 0; justify-content: center; padding: .45rem .3rem !important; font-size: .85rem; white-space: nowrap; }
  .gc-title { font-size: 2.2rem; }
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- examples
EXAMPLES = {
    "steady": dict(TYPICAL, school="GP", sex="F", age=17, address="U", Medu=4, Fedu=4,
                   Mjob="teacher", studytime=4, failures=0, higher="yes", internet="yes",
                   schoolsup="no", famsup="yes", goout=2, Dalc=1, Walc=1, absences=0,
                   famrel=5, health=4),
    "risk": dict(TYPICAL, school="MS", sex="M", age=18, address="R", Medu=1, Fedu=1,
                 Mjob="at_home", studytime=1, failures=2, higher="no", internet="no",
                 goout=5, Dalc=3, Walc=5, absences=14, famrel=3, health=3),
}


def set_values(values):
    """Example buttons: fill in the form and show the prediction straight away."""
    for c in FEATURES:
        st.session_state[c] = values[c]
    st.session_state["result_for"] = {c: values[c] for c in FEATURES}


def do_predict():
    """Predict button: remember the answers the prediction was made for."""
    st.session_state["result_for"] = {c: st.session_state[c] for c in FEATURES}


for c in FEATURES:
    if c not in st.session_state:
        st.session_state[c] = TYPICAL[c]


# ---------------------------------------------------------------- widgets
def choice(col):
    opts = OPTIONS[col]
    if len(opts) <= 2 and max(len(v) for v in opts.values()) <= 10:  # short binary answers: side-by-side radio
        st.radio(LABELS[col], list(opts), format_func=lambda k: opts[k], key=col, horizontal=True)
    else:
        st.selectbox(LABELS[col], list(opts), format_func=lambda k: opts[k], key=col)


def scale(col, lo, hi, help_text=None):
    labels = SCALES.get(col)
    fmt = (lambda v: labels[v]) if labels else (lambda v: str(v))
    st.select_slider(LABELS[col], options=list(range(lo, hi + 1)), format_func=fmt, key=col, help=help_text)


def current_values():
    return {c: st.session_state[c] for c in FEATURES}


# ---------------------------------------------------------------- visuals
TEXT = {"Fail": "#D32F2F", "Sufficient": "#C77700", "Good": "#5E9E1F", "Very good": "#15803D", "Excellent": "#0B6B4D"}


def pt(g, r, cx=130, cy=130):
    a = math.pi * g / 20
    return cx - r * math.cos(a), cy - r * math.sin(a)


def arc(g0, g1, r):
    x0, y0 = pt(g0, r)
    x1, y1 = pt(g1, r)
    return f"M {x0:.1f} {y0:.1f} A {r} {r} 0 0 1 {x1:.1f} {y1:.1f}"


def gauge_html(grade, raw):
    name, color = band_of(grade)
    lo, hi = max(0.0, grade - RMSE), min(20.0, grade + RMSE)
    avg = META["train_mean_g3"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 146">
<style>.v {{ animation: fill .8s cubic-bezier(.2,.8,.2,1) both; }} @keyframes fill {{ from {{ stroke-dasharray: 0 100; }} }}</style>
<path d="M 30 130 A 100 100 0 0 1 230 130" pathLength="100" fill="none" stroke="#E6EEE9" stroke-width="20" stroke-linecap="round"/>
<path d="{arc(lo, hi, 119)}" fill="none" stroke="{color}" stroke-opacity=".35" stroke-width="5" stroke-linecap="round"/>
<path class="v" d="M 30 130 A 100 100 0 0 1 230 130" pathLength="100" fill="none" stroke="{color}" stroke-width="20" stroke-linecap="round"
 stroke-dasharray="{max(grade, 0.01) / 20 * 100:.2f} 100"/>
</svg>"""
    src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    clamp = "" if abs(raw - grade) < 1e-9 else f'<div class="gc-clamp">Model output {raw:.1f} was limited to the 0–20 scale.</div>'
    return f"""
<div class="gc-card">
<div class="gc-card-top"><span>Predicted final grade</span><span class="gc-tag" style="background:{color}26;color:{TEXT[name]}">{name}</span></div>
<div class="gc-gwrap"><img src="{src}" alt="Gauge: predicted grade {grade:.1f} out of 20"><div class="gc-gnum" style="color:{TEXT[name]}">{grade:.1f}<small>/ 20</small></div></div>
<div class="gc-mini"><div>Likely range (± RMSE {RMSE:.2f})<b>{lo:.1f} – {hi:.1f}</b></div><div>Average student<b>{avg:.1f}</b></div></div>
{clamp}
</div>"""


def factors_html(parts, base, raw):
    top = sorted(parts.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
    m = max(0.5, max(abs(v) for _, v in top))
    rows = []
    for col, v in top:
        w = abs(v) / m * 48
        up = v >= 0
        bar = (f'<i style="left:50%;width:{w:.1f}%;background:#16A34A"></i>' if up else
               f'<i style="right:50%;width:{w:.1f}%;background:#E53935"></i>')
        rows.append(f"""<div class="gc-row"><div class="l">{LABELS[col]}</div>
<div class="gc-track"><u></u>{bar}</div>
<div class="v" style="color:{'#15803D' if up else '#D32F2F'}">{'+' if up else '−'}{abs(v):.2f}</div></div>""")
    return f"""{''.join(rows)}
<div class="gc-math">Average student <b>{base:.2f}</b> + all answers together <b>{raw - base:+.2f}</b> = <b>{raw:.2f}</b>.
Green pushes the grade up, red pulls it down (grade points vs. the average training student).</div>"""


def whatif_html(values):
    def card(title, col, options, labels):
        cells = []
        for o, lab in zip(options, labels):
            _, g = predict(model, dict(values, **{col: o}))
            _, colr = band_of(g)
            on = values[col] == o
            cells.append(f'<div class="gc-cell{" on" if on else ""}"><div class="g">{g:.1f}</div>'
                         f'<div class="k"><i style="display:inline-block;width:.5rem;height:.5rem;border-radius:50%;background:{colr};margin-right:.3rem"></i>{lab}</div></div>')
        return f'<div class="gc-wh">{title}</div><div class="gc-wrow">{"".join(cells)}</div>'

    return (card("If weekly study time were…", "studytime", [1, 2, 3, 4], SCALES["studytime"][1:]) +
            card("If past class failures were…", "failures", [0, 1, 2, 3], ["0", "1", "2", "3+"]))


# ================================================================ PAGE
res = st.session_state.get("result_for")          # answers at the moment Predict was pressed
raw, grade = predict(model, res) if res is not None else (None, None)
guess_gain = (1 - RMSE / META["mean_guess_rmse"]) * 100

st.html(f"""
<div class="gc-top">
  <div class="gc-logo">GradeCast</div>
  <div class="gc-nav"><span>Team 9</span><span>Intro to ML</span><span>Linear regression</span></div>
  <div class="gc-live">Predicted G3 <b>{"—" if grade is None else f"{grade:.1f}"}</b></div>
</div>""")
hero_l, hero_r = st.columns([1.5, 1], gap="large", vertical_alignment="center")
with hero_l:
    st.html("""<div class="gc-title">Know the grade<br><em>before the exam.</em></div><div class="gc-bar"></div>""")
with hero_r:
    st.html("""
<div class="gc-lead">Predicts a secondary-school student’s <b>final Portuguese grade (0–20)</b> from background,
study habits and lifestyle. Fill in the student profile and press <b>Predict</b>.</div>""")
st.html(f"""
<div class="gc-stats">
  <div class="gc-stat"><b>{META['n_train']}</b><span>students in training</span></div>
  <div class="gc-stat"><b>{RMSE:.2f}</b><span>test RMSE, grade points</span></div>
  <div class="gc-stat"><b>{guess_gain:.0f}%</b><span>better than guessing the average ({META['mean_guess_rmse']:.2f})</span></div>
  <div class="gc-stat"><b>R² {META['test_r2']:.2f}</b><span>MAE {META['test_mae']:.2f} · {META['n_test']} test students</span></div>
</div>""")

left, right = st.columns([1.2, 1], gap="large")

with left:
    st.html('<div class="gc-h gc-formmark"><span class="gc-step">1</span>Student profile</div>'
            '<div class="gc-sub">Pick an example student or fill in the answers, then press Predict.</div>')
    e1, e2, e3 = st.columns(3)
    e1.button("Steady student", on_click=set_values, args=(EXAMPLES["steady"],), use_container_width=True, key="ex_steady")
    e2.button("At-risk student", on_click=set_values, args=(EXAMPLES["risk"],), use_container_width=True, key="ex_risk")
    e3.button("Typical student", on_click=set_values, args=(TYPICAL,), use_container_width=True, key="ex_typ")

    t1, t2, t3 = st.tabs(["Study & school", "Family", "Lifestyle"])
    with t1:
        a, b = st.columns(2)
        with a:
            scale("studytime", 1, 4)
            scale("failures", 0, 3)
            st.number_input(LABELS["absences"], min_value=0, max_value=93, step=1, key="absences")
            choice("school")
            scale("traveltime", 1, 4)
        with b:
            choice("higher")
            choice("schoolsup")
            choice("paid")
            choice("reason")
    with t2:
        a, b = st.columns(2)
        with a:
            scale("Medu", 0, 4)
            choice("Mjob")
            choice("famsup")
            choice("guardian")
            choice("famsize")
        with b:
            scale("Fedu", 0, 4)
            choice("Fjob")
            choice("Pstatus")
            scale("famrel", 1, 5, "1 = very bad, 5 = excellent")
            choice("internet")
    with t3:
        a, b = st.columns(2)
        with a:
            st.slider(LABELS["age"], 15, 22, key="age")
            choice("sex")
            choice("address")
            choice("activities")
            choice("romantic")
            choice("nursery")
        with b:
            scale("freetime", 1, 5, "1 = very low, 5 = very high")
            scale("goout", 1, 5, "1 = very low, 5 = very high")
            scale("Dalc", 1, 5, "1 = very low, 5 = very high")
            scale("Walc", 1, 5, "1 = very low, 5 = very high")
            scale("health", 1, 5, "1 = very bad, 5 = very good")

    st.write("")
    st.button("Predict final grade", on_click=do_predict, type="primary", use_container_width=True, key="predict")

with right:
    st.html('<div class="gc-h gc-sticky"><span class="gc-step">2</span>Prediction</div>')
    if res is None:
        st.html("""<div class="gc-card gc-empty"><div class="gc-dash">—</div>
<div class="gc-empty-t">Your prediction appears here</div>
<div class="gc-empty-s">Choose an example student or fill in the profile, then press <b>Predict final grade</b>.</div></div>""")
    else:
        st.html(gauge_html(grade, raw))
        if res != current_values():
            st.html('<div class="gc-stale">You changed the profile. Press <b>Predict final grade</b> to update the prediction.</div>')
        parts, base = contributions(model, META, res)
        with st.container(border=True, key="explain"):
            w1, w2 = st.tabs(["Why this grade?", "What if…?"])
            with w1:
                st.html('<div class="gc-sub">The 6 answers that moved this prediction most.</div>' + factors_html(parts, base, raw))
            with w2:
                st.html('<div class="gc-sub">Same student, one answer changed.</div>' + whatif_html(res))

st.html(f"""
<div class="gc-foot">
<div><b>Limitation.</b> The model cannot foresee a student who leaves the course (final grade 0), and it pulls predictions toward the middle,
so very strong students are often under-predicted. Use it to start a conversation about support, not to judge a student.</div>
<div>Data: UCI Student Performance<br>Linear regression · {META['n_train']} students · test RMSE {RMSE:.2f}</div>
</div>""")
