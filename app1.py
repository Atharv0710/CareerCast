"""
CareerCast · Neural Career Intelligence System
================================================
Futuristic dark-theme Streamlit career prediction app.

Usage:
    streamlit run app.py

Place model .pkl files alongside this script for real predictions.
Falls back to demo mode automatically if models are absent.
"""

import streamlit as st
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CareerCast · Neural AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# ░░  FUTURISTIC DARK THEME CSS  ░░
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800;900&family=Rajdhani:wght@300;400;500;600;700&family=Share+Tech+Mono&display=swap');

:root {
    --bg-base:       #030712;
    --bg-surface:    #0a0f1e;
    --bg-card:       #0d1426;
    --border:        rgba(0,255,213,0.15);
    --border-bright: rgba(0,255,213,0.45);
    --cyan:          #00ffd5;
    --cyan-dim:      rgba(0,255,213,0.6);
    --cyan-glow:     rgba(0,255,213,0.08);
    --blue:          #0ea5e9;
    --violet:        #8b5cf6;
    --amber:         #f59e0b;
    --red:           #ef4444;
    --green:         #22c55e;
    --text-primary:  #e2e8f0;
    --text-sec:      #64748b;
    --text-muted:    #334155;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main {
    background-color: var(--bg-base) !important;
    font-family: 'Rajdhani', sans-serif !important;
    color: var(--text-primary) !important;
}

/* Animated grid */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0;
    background-image:
        linear-gradient(rgba(0,255,213,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,255,213,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none; z-index: 0;
}

/* Scanlines */
[data-testid="stAppViewContainer"]::after {
    content: '';
    position: fixed; top: -100%; left: 0; right: 0; height: 200%;
    background: repeating-linear-gradient(
        0deg, transparent, transparent 2px,
        rgba(0,0,0,0.07) 2px, rgba(0,0,0,0.07) 4px);
    pointer-events: none; z-index: 0;
    animation: scanlines 8s linear infinite;
}
@keyframes scanlines {
    0%   { transform: translateY(0); }
    100% { transform: translateY(50%); }
}

[data-testid="stAppViewContainer"] > .main > .block-container {
    max-width: 1240px;
    padding: 2rem 2rem 5rem;
    position: relative; z-index: 1;
}

#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"]   { display: none; }
[data-testid="stDecoration"]{ display: none; }

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--cyan); border-radius: 2px; }

/* ── HERO ── */
.hero {
    text-align: center; padding: 3.5rem 0 2.5rem;
    position: relative; margin-bottom: 3rem;
}
.hero::after {
    content: ''; position: absolute; bottom: 0; left: 50%;
    transform: translateX(-50%); width: 60%; height: 1px;
    background: linear-gradient(90deg, transparent, var(--cyan), transparent);
}
.hero-eyebrow {
    display: inline-flex; align-items: center; gap: 0.5rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem; letter-spacing: 0.22em; color: var(--cyan);
    text-transform: uppercase; margin-bottom: 1.2rem;
    border: 1px solid var(--border-bright); padding: 0.35rem 1rem;
    border-radius: 2px; background: var(--cyan-glow);
    animation: pulse-border 3s ease-in-out infinite;
}
@keyframes pulse-border {
    0%,100% { box-shadow: 0 0 6px rgba(0,255,213,0.2); }
    50%      { box-shadow: 0 0 18px rgba(0,255,213,0.5); }
}
.hero-dot {
    width: 6px; height: 6px; background: var(--cyan); border-radius: 50%;
    animation: blink 1.2s step-end infinite;
}
@keyframes blink { 0%,100% { opacity:1; } 50% { opacity:0; } }

.hero-title {
    font-family: 'Orbitron', monospace;
    font-size: clamp(2rem, 5.5vw, 4rem);
    font-weight: 900; letter-spacing: 0.04em; line-height: 1.05; color: #fff;
    text-shadow: 0 0 40px rgba(0,255,213,0.25); margin-bottom: 0.5rem;
}
.hero-title .glow {
    color: var(--cyan);
    text-shadow: 0 0 20px var(--cyan), 0 0 60px rgba(0,255,213,0.3);
}
.hero-sub {
    font-size: 1rem; color: var(--text-sec); font-weight: 400;
    letter-spacing: 0.04em; max-width: 540px; margin: 0.8rem auto 0; line-height: 1.6;
}

/* ── DEMO BADGE ── */
.demo-badge {
    display: inline-flex; align-items: center; gap: 0.5rem;
    background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.4);
    border-radius: 4px; padding: 0.5rem 1rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem; color: var(--amber); letter-spacing: 0.08em; margin-bottom: 2rem;
}

/* ── SECTION LABEL ── */
.sec-label {
    font-family: 'Share Tech Mono', monospace; font-size: 0.6rem;
    letter-spacing: 0.25em; text-transform: uppercase; color: var(--cyan);
    margin-bottom: 1rem; display: flex; align-items: center; gap: 0.8rem;
}
.sec-label::before { content: '//'; color: var(--cyan-dim); font-size: 0.75rem; }
.sec-label::after {
    content: ''; flex: 1; height: 1px;
    background: linear-gradient(90deg, var(--border-bright), transparent);
}

/* ── CARDS ── */
.card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 8px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;
    position: relative; overflow: hidden;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--cyan), transparent);
    opacity: 0; transition: opacity 0.3s ease;
}
.card:hover { border-color: var(--border-bright); box-shadow: 0 0 30px rgba(0,255,213,0.06); }
.card:hover::before { opacity: 1; }
.card::after {
    content: ''; position: absolute; bottom: 0; right: 0;
    width: 40px; height: 40px;
    border-bottom: 1px solid var(--border); border-right: 1px solid var(--border);
    border-radius: 0 0 8px 0;
}
.card-title {
    font-family: 'Share Tech Mono', monospace; font-size: 0.65rem; font-weight: 700;
    letter-spacing: 0.2em; text-transform: uppercase; color: var(--cyan-dim);
    margin-bottom: 1.3rem; padding-bottom: 0.75rem; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 0.5rem;
}
.card-title::before { content: '▶'; font-size: 0.5rem; color: var(--cyan); }

/* ── STREAMLIT WIDGETS ── */
[data-testid="stSlider"] > div > div > div > div { background: var(--cyan) !important; }
[data-testid="stSlider"] label {
    font-family: 'Rajdhani', sans-serif !important; font-size: 0.82rem !important;
    font-weight: 600 !important; color: var(--text-primary) !important;
}
[data-testid="stSelectbox"] label {
    font-family: 'Rajdhani', sans-serif !important; font-size: 0.82rem !important;
    font-weight: 600 !important; color: var(--text-primary) !important;
}
[data-testid="stSelectbox"] > div > div {
    background: var(--bg-base) !important; border: 1px solid var(--border) !important;
    border-radius: 4px !important; color: var(--text-primary) !important;
}
[data-testid="stCheckbox"] label {
    font-family: 'Rajdhani', sans-serif !important; font-size: 0.85rem !important;
    font-weight: 500 !important; color: var(--text-primary) !important;
}
p, li, div { color: var(--text-primary) !important; }

/* ── BUTTON ── */
div[data-testid="stButton"] > button {
    background: transparent !important; color: var(--cyan) !important;
    border: 1px solid var(--cyan) !important; border-radius: 4px !important;
    font-family: 'Orbitron', monospace !important; font-size: 0.78rem !important;
    font-weight: 700 !important; letter-spacing: 0.18em !important;
    padding: 0.9rem 2.5rem !important; transition: all 0.25s ease !important;
    width: 100% !important; text-transform: uppercase !important;
    text-shadow: 0 0 10px var(--cyan) !important;
    box-shadow: 0 0 20px rgba(0,255,213,0.1), inset 0 0 20px rgba(0,255,213,0.03) !important;
}
div[data-testid="stButton"] > button:hover {
    background: rgba(0,255,213,0.08) !important;
    box-shadow: 0 0 40px rgba(0,255,213,0.3) !important;
    transform: translateY(-2px) !important;
}

/* ── PROGRESS BAR ── */
.stProgress > div > div {
    background: rgba(0,255,213,0.1) !important; border-radius: 2px !important;
    border: 1px solid var(--border) !important;
}
.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--cyan), var(--blue)) !important;
    border-radius: 2px !important; box-shadow: 0 0 10px rgba(0,255,213,0.4) !important;
}

/* ── METRIC CARDS ── */
[data-testid="metric-container"] {
    background: var(--bg-card) !important; border: 1px solid var(--border) !important;
    border-radius: 8px !important; padding: 1.2rem !important;
    position: relative !important; overflow: hidden !important;
}
[data-testid="metric-container"]::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, var(--cyan), var(--blue), var(--violet));
}
[data-testid="metric-container"] label {
    font-family: 'Share Tech Mono', monospace !important; font-size: 0.58rem !important;
    letter-spacing: 0.18em !important; text-transform: uppercase !important;
    color: var(--text-sec) !important; font-weight: 400 !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Orbitron', monospace !important; font-size: 1.6rem !important;
    font-weight: 700 !important; color: var(--cyan) !important;
    text-shadow: 0 0 20px rgba(0,255,213,0.4) !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-family: 'Share Tech Mono', monospace !important; font-size: 0.7rem !important;
}

/* ── RESULT BANNER ── */
.result-banner {
    background: linear-gradient(135deg, #050d1a 0%, #0a1628 50%, #050d1a 100%);
    border: 1px solid var(--border-bright); border-radius: 10px;
    padding: 2rem 2.5rem; margin: 2rem 0;
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 1.5rem;
    position: relative; overflow: hidden;
    box-shadow: 0 0 60px rgba(0,255,213,0.07);
}
.result-banner::before {
    content: ''; position: absolute; inset: 0;
    background: radial-gradient(ellipse at 20% 50%, rgba(0,255,213,0.04) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 50%, rgba(14,165,233,0.04) 0%, transparent 60%);
}
.result-banner::after {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--cyan), var(--blue), transparent);
}
.rbl {
    font-family: 'Share Tech Mono', monospace; font-size: 0.58rem;
    letter-spacing: 0.2em; text-transform: uppercase; color: var(--text-sec); margin-bottom: 0.3rem;
}
.rbv {
    font-family: 'Orbitron', monospace; font-size: 1.7rem; font-weight: 700; color: #fff;
    text-shadow: 0 0 20px rgba(255,255,255,0.2);
}
.rbv.cyan  { color: var(--cyan);  text-shadow: 0 0 20px rgba(0,255,213,0.5); }
.rbv.blue  { color: var(--blue);  text-shadow: 0 0 20px rgba(14,165,233,0.5); }
.rbv.amber { color: var(--amber); text-shadow: 0 0 20px rgba(245,158,11,0.5); }

/* ── PILLS ── */
.pill-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.6rem 0; }
.pill {
    display: inline-flex; align-items: center; gap: 0.3rem;
    border-radius: 3px; padding: 0.3rem 0.75rem;
    font-family: 'Share Tech Mono', monospace; font-size: 0.67rem;
    letter-spacing: 0.05em; border: 1px solid; background: transparent;
}
.pill.green  { border-color: rgba(34,197,94,0.4);  color: #4ade80;  background: rgba(34,197,94,0.06); }
.pill.red    { border-color: rgba(239,68,68,0.4);   color: #f87171;  background: rgba(239,68,68,0.06); }
.pill.cyan   { border-color: rgba(0,255,213,0.4);   color: var(--cyan); background: var(--cyan-glow); }
.pill.amber  { border-color: rgba(245,158,11,0.4);  color: #fbbf24;  background: rgba(245,158,11,0.06); }

/* ── INFO ROW ── */
.info-row {
    display: flex; gap: 0.7rem; align-items: flex-start;
    background: rgba(0,255,213,0.03); border-radius: 4px; padding: 0.75rem 1rem;
    border-left: 2px solid var(--cyan); margin: 0.5rem 0;
    font-size: 0.85rem; line-height: 1.5;
}
.info-row b { color: var(--cyan) !important; }

/* ── GAUGES ── */
.gauge-num {
    font-family: 'Orbitron', monospace; font-size: 2.8rem; font-weight: 900;
    color: var(--cyan); text-shadow: 0 0 30px rgba(0,255,213,0.5); line-height: 1;
}
.gauge-label {
    font-family: 'Share Tech Mono', monospace; font-size: 0.6rem;
    letter-spacing: 0.18em; text-transform: uppercase; color: var(--text-sec); margin-top: 0.4rem;
}

/* ── PROGRESS WRAPPER ── */
.prog-wrap { margin: 0.5rem 0 1.2rem; }
.prog-label {
    font-family: 'Share Tech Mono', monospace; font-size: 0.65rem; color: var(--text-sec);
    margin-bottom: 0.4rem; display: flex; justify-content: space-between; letter-spacing: 0.08em;
}
.prog-label b { color: var(--cyan); font-family: 'Orbitron', monospace; }

/* ── DIVIDER ── */
.h-rule { border: none; border-top: 1px solid var(--border); margin: 2.5rem 0; position: relative; }
.h-rule::after {
    content: '◆'; position: absolute; top: 50%; left: 50%;
    transform: translate(-50%, -50%); color: var(--cyan); font-size: 0.5rem;
    background: var(--bg-base); padding: 0 0.5rem;
}

/* ── PLACEHOLDER ── */
.placeholder { text-align: center; padding: 4rem 0; }
.placeholder-icon {
    font-size: 3rem; margin-bottom: 1rem;
    filter: drop-shadow(0 0 12px var(--cyan));
    animation: float 3s ease-in-out infinite;
}
@keyframes float {
    0%,100% { transform: translateY(0); }
    50%      { transform: translateY(-8px); }
}
.placeholder-text {
    font-family: 'Share Tech Mono', monospace; font-size: 0.72rem;
    letter-spacing: 0.2em; text-transform: uppercase; color: var(--text-sec);
    line-height: 2;
}

/* ── REC ITEMS ── */
.rec-item {
    display: flex; gap: 0.8rem; align-items: flex-start;
    padding: 0.7rem 0; border-bottom: 1px solid var(--border);
    font-size: 0.88rem; line-height: 1.5;
}
.rec-item:last-child { border-bottom: none; }
.rec-num {
    font-family: 'Orbitron', monospace; font-size: 0.65rem; font-weight: 700;
    color: var(--cyan); min-width: 1.5rem; padding-top: 0.1rem;
}

/* ── FOOTER ── */
.footer {
    text-align: center; font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem; color: var(--text-muted); letter-spacing: 0.15em; padding-bottom: 2rem;
}
.footer span { color: var(--cyan); }

@media (max-width: 768px) {
    .result-banner { flex-direction: column; }
    [data-testid="stAppViewContainer"] > .main > .block-container { padding: 1rem; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    try:
        import joblib
        models = {
            "placement": joblib.load("placement_model.pkl"),
            "role":      joblib.load("role_model.pkl"),
            "salary":    joblib.load("salary_model.pkl"),
            "le_gender": joblib.load("le_gender.pkl"),
            "le_degree": joblib.load("le_degree.pkl"),
            "le_branch": joblib.load("le_branch.pkl"),
        }
        return models, False
    except Exception:
        return None, True


models, DEMO_MODE = load_models()

ROLE_LABELS = {
    0: "Web Developer", 1: "Data Analyst", 2: "Data Scientist",
    3: "ML Engineer",   4: "AI Engineer",
}
ROLE_SALARY_MAP = {
    "Web Developer": 5.5, "Data Analyst": 6.0, "Data Scientist": 9.5,
    "ML Engineer": 11.0,  "AI Engineer": 13.0,
}
DATASET_AVERAGES = {"CGPA": 7.4, "Aptitude": 62.0, "Communication": 65.0}


# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────
def build_feature_vector(inputs: dict) -> np.ndarray:
    gender_enc = 0 if inputs["gender"] == "Male" else 1
    degree_map = {"B.Tech":0,"BCA":1,"MCA":2,"M.Tech":3,"BBA":4,"MBA":5}
    branch_map = {"CSE":0,"IT":1,"ECE":2,"Mechanical":3,"Civil":4,"Data Science":5}
    dsa_map    = {"Beginner":0,"Intermediate":1,"Advanced":2}
    return np.array([[
        inputs["age"], gender_enc,
        degree_map.get(inputs["degree"],0), branch_map.get(inputs["branch"],0),
        inputs["cgpa"], inputs["tenth"], inputs["twelfth"],
        inputs["aptitude"], inputs["communication"], inputs["teamwork"],
        inputs["projects"], inputs["internships"], inputs["certifications"],
        dsa_map.get(inputs["dsa_level"],0),
        int(inputs["python"]), int(inputs["java"]),
        int(inputs["javascript"]), int(inputs["sql"]),
        int(inputs["webdev"]), int(inputs["data_analysis"]),
        int(inputs["machine_learning"]), int(inputs["deep_learning"]),
        int(inputs["hackathons"]),
    ]])


# ─────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────
def predict_outcomes(inputs: dict) -> dict:
    features = build_feature_vector(inputs)
    if not DEMO_MODE and models is not None:
        try:
            pp      = float(models["placement"].predict_proba(features)[0][1])
            ri      = int(models["role"].predict(features)[0])
            rl      = ROLE_LABELS.get(ri, str(ri))
            sal     = float(models["salary"].predict(features)[0])
            rproba  = models["role"].predict_proba(features)[0]
            rc      = float(max(rproba))
            ap      = {ROLE_LABELS[i]: float(p) for i, p in enumerate(rproba)}
            return dict(placement_prob=pp, role=rl, salary=sal, role_conf=rc, all_proba=ap, demo=False)
        except Exception:
            pass
    return _demo_predict(inputs)


def _demo_predict(inputs: dict) -> dict:
    cgpa_n  = (inputs["cgpa"] - 5) / 5
    apt_n   = inputs["aptitude"] / 100
    comm_n  = inputs["communication"] / 100
    skill_n = sum([inputs["python"], inputs["java"], inputs["javascript"], inputs["sql"],
                   inputs["webdev"], inputs["data_analysis"],
                   inputs["machine_learning"], inputs["deep_learning"]]) / 8

    pp = min(0.97, max(0.05,
        0.25*cgpa_n + 0.20*apt_n + 0.15*comm_n + 0.20*skill_n
        + 0.10*(inputs["internships"]/3) + 0.10*(inputs["projects"]/10)))

    if   inputs["deep_learning"]:      role = "AI Engineer"
    elif inputs["machine_learning"]:   role = "ML Engineer"
    elif inputs["data_analysis"] and not inputs["webdev"]:
        role = "Data Scientist" if inputs["cgpa"] >= 7.5 else "Data Analyst"
    elif inputs["webdev"] or inputs["javascript"]: role = "Web Developer"
    else: role = "Data Analyst"

    sal = round(ROLE_SALARY_MAP[role] + cgpa_n*6 + skill_n*4 + inputs["internships"]*0.8, 2)
    rc  = min(0.94, 0.6 + skill_n*0.3 + cgpa_n*0.1)
    ap  = {r: (1-rc)/(len(ROLE_LABELS)-1) for r in ROLE_LABELS.values()}
    ap[role] = rc

    return dict(placement_prob=pp, role=role, salary=sal, role_conf=rc, all_proba=ap, demo=True)


# ─────────────────────────────────────────────
# AI INSIGHTS
# ─────────────────────────────────────────────
def compute_insights(inputs: dict, results: dict) -> dict:
    skills      = ["python","java","javascript","sql","webdev",
                   "data_analysis","machine_learning","deep_learning"]
    skill_count = sum(int(inputs[s]) for s in skills)
    skill_score = round(skill_count / len(skills) * 10, 1)

    career_fit = min(100.0, round(
        0.30*((inputs["cgpa"]-5)/5)*100 + 0.20*inputs["aptitude"]
        + 0.20*inputs["communication"] + 0.15*(inputs["internships"]/3*100)
        + 0.15*(inputs["projects"]/10*100), 1))

    role_skill_needs = {
        "Web Developer":  ["javascript","webdev","sql"],
        "Data Analyst":   ["sql","python","data_analysis"],
        "Data Scientist": ["python","machine_learning","sql"],
        "ML Engineer":    ["python","machine_learning","deep_learning"],
        "AI Engineer":    ["python","deep_learning","machine_learning"],
    }
    missing = [s.replace("_"," ").title()
               for s in role_skill_needs.get(results["role"],[]) if not inputs.get(s)]
    growth = "High" if inputs["certifications"]>=3 and skill_count>=4 else \
             "Medium" if skill_count>=2 else "Low"
    salary_vs = results["salary"] - (ROLE_SALARY_MAP.get(results["role"],7.0) + 2.0)

    recs = []
    if inputs["cgpa"] < 7.0:
        recs.append("Boost CGPA above 7.5 — top-tier firm shortlists begin here.")
    if inputs["internships"] == 0:
        recs.append("Complete at least one industry internship to close the experience gap.")
    if inputs["projects"] < 3:
        recs.append("Ship 3–5 portfolio projects with live demos on GitHub.")
    if inputs["certifications"] < 2:
        recs.append("Earn 2+ cloud or domain certifications (AWS, GCP, Coursera Pro).")
    if inputs["communication"] < 60:
        recs.append("Sharpen communication — join Toastmasters or do mock interviews.")
    if not inputs["hackathons"]:
        recs.append("Compete in hackathons for rapid skill growth and network expansion.")
    if missing:
        recs.append(f"Close skill gaps for {results['role']}: {', '.join(missing)}.")
    if not recs:
        recs.append("Elite profile. Target FAANG and open-source contributions next.")

    return dict(career_fit=career_fit, skill_score=skill_score, missing_skills=missing,
                growth=growth, salary_vs_market=salary_vs, recommendations=recs)


# ─────────────────────────────────────────────
# CYBERPUNK RADAR CHART (SVG)
# ─────────────────────────────────────────────
def render_radar(inputs: dict) -> str:
    labels = ["Python", "Web Dev", "Data Analysis", "ML", "Deep Learning"]
    keys   = ["python", "webdev", "data_analysis", "machine_learning", "deep_learning"]
    values = [1.0 if inputs[k] else 0.0 for k in keys]

    cx, cy, r = 180, 165, 110
    n = len(labels)
    angles = [2*np.pi*i/n - np.pi/2 for i in range(n)]

    def pt(angle, radius):
        return cx + radius*np.cos(angle), cy + radius*np.sin(angle)

    parts = [
        '<svg viewBox="0 0 360 330" xmlns="http://www.w3.org/2000/svg" '
        'style="width:100%;max-width:400px;display:block;margin:auto">',
        '<defs>'
        '<filter id="glow"><feGaussianBlur stdDeviation="4" result="cb"/>'
        '<feMerge><feMergeNode in="cb"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
        '<radialGradient id="rfill" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#00ffd5" stop-opacity="0.18"/>'
        '<stop offset="100%" stop-color="#00ffd5" stop-opacity="0.03"/>'
        '</radialGradient>'
        '</defs>',
    ]

    # Grid rings
    for frac, op in [(0.25,0.12),(0.5,0.18),(0.75,0.25),(1.0,0.35)]:
        pts = " ".join(f"{pt(a,r*frac)[0]:.1f},{pt(a,r*frac)[1]:.1f}" for a in angles)
        parts.append(f'<polygon points="{pts}" fill="none" stroke="#00ffd5" stroke-width="1" opacity="{op}"/>')

    # Axes
    for a in angles:
        x, y = pt(a, r)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#00ffd5" stroke-width="0.8" opacity="0.2"/>')

    # Data area
    data_pts = " ".join(f"{pt(a,r*v)[0]:.1f},{pt(a,r*v)[1]:.1f}" for a, v in zip(angles, values))
    parts.append(f'<polygon points="{data_pts}" fill="url(#rfill)" stroke="#00ffd5" stroke-width="2" filter="url(#glow)"/>')

    # Dots
    for a, v in zip(angles, values):
        x, y = pt(a, r*v)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#00ffd5" filter="url(#glow)"/>')

    # Labels
    for a, label in zip(angles, labels):
        lx, ly = pt(a, r+26)
        anchor = "middle"
        if lx < cx - 15: anchor = "end"
        elif lx > cx + 15: anchor = "start"
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
            f'font-family="Share Tech Mono,monospace" font-size="11" fill="#64748b">{label}</text>'
        )

    # Center
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="#00ffd5" opacity="0.6"/>')
    parts.append("</svg>")
    return "\n".join(parts)


# ─────────────────────────────────────────────
# ══════════════ MAIN UI ══════════════
# ─────────────────────────────────────────────
def main():

    # ── HERO ──
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">
            <div class="hero-dot"></div>
            NEURAL CAREER INTELLIGENCE SYSTEM v2.0
        </div>
        <h1 class="hero-title">CAREER<br><span class="glow">TRAJECTORY</span></h1>
        <p class="hero-sub">
            Feed your academic vector into the neural engine — receive your
            placement probability, role match, and salary projection.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if DEMO_MODE:
        st.markdown("""
        <div class="demo-badge">
            ⚡ DEMO_MODE=TRUE &nbsp;·&nbsp; PKL_MODELS_NOT_FOUND &nbsp;·&nbsp; HEURISTIC_ENGINE_ACTIVE
        </div>
        """, unsafe_allow_html=True)

    # ── ROW 1: ACADEMIC + SKILLS ──
    col_a, col_s = st.columns(2, gap="large")

    with col_a:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">ACADEMIC PROFILE</div>', unsafe_allow_html=True)
        age     = st.slider("Age", 18, 30, 21)
        cgpa    = st.slider("CGPA", 5.0, 10.0, 7.5, 0.1)
        tenth   = st.slider("10th Percentage", 40.0, 100.0, 78.0, 0.5)
        twelfth = st.slider("12th Percentage", 40.0, 100.0, 74.0, 0.5)
        st.markdown("<br>", unsafe_allow_html=True)
        gender = st.selectbox("Gender", ["Male","Female","Other"])
        degree = st.selectbox("Degree", ["B.Tech","BCA","MCA","M.Tech","BBA","MBA"])
        branch = st.selectbox("Branch", ["CSE","IT","ECE","Mechanical","Civil","Data Science"])
        st.markdown('</div>', unsafe_allow_html=True)

    with col_s:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">TECHNICAL SKILL MATRIX</div>', unsafe_allow_html=True)
        dsa_level = st.selectbox("DSA Proficiency Level", ["Beginner","Intermediate","Advanced"])
        st.markdown("**// LANGUAGES**")
        c1, c2 = st.columns(2)
        with c1:
            python     = st.checkbox("⬡  Python")
            javascript = st.checkbox("⬡  JavaScript")
        with c2:
            java = st.checkbox("⬡  Java")
            sql  = st.checkbox("⬡  SQL")
        st.markdown("**// DOMAINS**")
        c3, c4 = st.columns(2)
        with c3:
            webdev           = st.checkbox("⬡  Web Dev")
            machine_learning = st.checkbox("⬡  ML")
        with c4:
            data_analysis = st.checkbox("⬡  Data Analysis")
            deep_learning = st.checkbox("⬡  Deep Learning")
        st.markdown("**// EXTRAS**")
        hackathons = st.checkbox("⬡  Hackathon Participant")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── ROW 2: EXPERIENCE + SCORES ──
    col_e, col_sc = st.columns(2, gap="large")

    with col_e:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">EXPERIENCE LOG</div>', unsafe_allow_html=True)
        projects       = st.slider("Projects Completed",    0, 10, 3)
        internships    = st.slider("Internships",           0, 5,  1)
        certifications = st.slider("Certifications",        0, 10, 2)
        teamwork       = st.slider("Teamwork Score (1–10)", 1, 10, 7)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_sc:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">COGNITIVE SCORES</div>', unsafe_allow_html=True)
        aptitude      = st.slider("Aptitude Score (0–100)",      0, 100, 68)
        communication = st.slider("Communication Score (0–100)", 0, 100, 72)
        st.markdown("""
        <div class="info-row" style="margin-top:1rem;">
            📡 Scores reflect mock test performance, GD rounds, and HR assessment benchmarks.
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── PREDICT BUTTON ──
    st.markdown("<br>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        predict_clicked = st.button("⚡ INITIALISE PREDICTION SEQUENCE")

    # ──────────────────────────────────────────
    # RESULTS
    # ──────────────────────────────────────────
    if predict_clicked:
        inputs = dict(
            age=age, gender=gender, degree=degree, branch=branch,
            cgpa=cgpa, tenth=tenth, twelfth=twelfth,
            aptitude=aptitude, communication=communication,
            teamwork=teamwork, projects=projects,
            internships=internships, certifications=certifications,
            dsa_level=dsa_level,
            python=python, java=java, javascript=javascript, sql=sql,
            webdev=webdev, data_analysis=data_analysis,
            machine_learning=machine_learning, deep_learning=deep_learning,
            hackathons=hackathons,
        )

        with st.spinner("⚙ Running neural inference pipeline…"):
            results  = predict_outcomes(inputs)
            insights = compute_insights(inputs, results)

        placement_pct = round(results["placement_prob"] * 100, 1)
        salary_fmt    = f"₹{results['salary']:.1f} LPA"
        role_conf_pct = round(results["role_conf"] * 100, 1)

        st.markdown('<hr class="h-rule">', unsafe_allow_html=True)
        st.markdown('<div class="sec-label">PREDICTION OUTPUT</div>', unsafe_allow_html=True)

        # ── Result Banner ──
        st.markdown(f"""
        <div class="result-banner">
            <div>
                <div class="rbl">// PLACEMENT PROBABILITY</div>
                <div class="rbv cyan">{placement_pct}%</div>
            </div>
            <div>
                <div class="rbl">// PREDICTED ROLE</div>
                <div class="rbv">{results['role']}</div>
            </div>
            <div>
                <div class="rbl">// ESTIMATED SALARY</div>
                <div class="rbv amber">{salary_fmt}</div>
            </div>
            <div>
                <div class="rbl">// ROLE CONFIDENCE</div>
                <div class="rbv blue">{role_conf_pct}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Progress Bar ──
        st.markdown(
            '<div class="prog-wrap">'
            f'<div class="prog-label"><span>PLACEMENT_PROBABILITY</span><b>{placement_pct}%</b></div>',
            unsafe_allow_html=True
        )
        st.progress(results["placement_prob"])
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Metrics ──
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🎯 Career Fit",    f"{insights['career_fit']:.1f} / 100")
        m2.metric("💡 Skill Score",   f"{insights['skill_score']} / 10")
        m3.metric("📈 Growth Vector", insights["growth"])
        delta_str = f"{'▲' if insights['salary_vs_market'] >= 0 else '▼'} ₹{abs(insights['salary_vs_market']):.1f} LPA"
        m4.metric("💰 vs Market",     salary_fmt, delta_str)

        # ── VISUALIZATIONS ──
        st.markdown('<hr class="h-rule">', unsafe_allow_html=True)
        st.markdown('<div class="sec-label">DATA VISUALISATION</div>', unsafe_allow_html=True)

        v1, v2 = st.columns(2, gap="large")
        with v1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">YOU vs DATASET AVERAGE</div>', unsafe_allow_html=True)
            chart_data = pd.DataFrame({
                "Metric":  ["CGPA ×10","Aptitude","Communication"],
                "You":     [cgpa*10, aptitude, communication],
                "Average": [DATASET_AVERAGES["CGPA"]*10,
                            DATASET_AVERAGES["Aptitude"],
                            DATASET_AVERAGES["Communication"]],
            }).set_index("Metric")
            st.bar_chart(chart_data, height=250, color=["#00ffd5","#334155"])
            st.markdown('</div>', unsafe_allow_html=True)

        with v2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">SKILL RADAR MATRIX</div>', unsafe_allow_html=True)
            st.markdown(render_radar(inputs), unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">ROLE PROBABILITY DISTRIBUTION</div>', unsafe_allow_html=True)
        role_df = pd.DataFrame({
            "Role":        list(results["all_proba"].keys()),
            "Probability": [round(v*100,1) for v in results["all_proba"].values()],
        }).set_index("Role")
        st.bar_chart(role_df, height=200, color="#00ffd5")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── AI INSIGHTS ──
        st.markdown('<hr class="h-rule">', unsafe_allow_html=True)
        st.markdown('<div class="sec-label">NEURAL INSIGHT ENGINE</div>', unsafe_allow_html=True)

        ins_l, ins_r = st.columns(2, gap="large")

        with ins_l:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">PROFILE DIAGNOSTICS</div>', unsafe_allow_html=True)

            gp = {
                "High":   '<span class="pill green">▲ HIGH GROWTH VECTOR</span>',
                "Medium": '<span class="pill amber">◆ MEDIUM GROWTH VECTOR</span>',
                "Low":    '<span class="pill red">▼ LOW GROWTH VECTOR</span>',
            }[insights["growth"]]
            st.markdown(f'<div class="pill-row">{gp}</div>', unsafe_allow_html=True)

            if insights["missing_skills"]:
                missing_html = "".join(
                    f'<span class="pill red">⚠ {s}</span>' for s in insights["missing_skills"]
                )
                st.markdown(f"""
                <p style="font-family:Share Tech Mono,monospace;font-size:0.62rem;
                   color:#64748b;margin:1rem 0 0.4rem;letter-spacing:0.1em;">
                   MISSING_SKILLS → {results['role'].upper()}:</p>
                <div class="pill-row">{missing_html}</div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="pill-row">'
                    '<span class="pill green">✓ ALL CORE SKILLS DETECTED</span>'
                    '</div>', unsafe_allow_html=True
                )

            direction = "ABOVE" if insights["salary_vs_market"] >= 0 else "BELOW"
            st.markdown(f"""
            <div class="info-row" style="margin-top:1rem;">
                💰 Projected salary is
                <b>₹{abs(insights['salary_vs_market']):.1f} LPA {direction}</b>
                market average for {results['role']}.
            </div>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with ins_r:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">OPTIMISATION DIRECTIVES</div>', unsafe_allow_html=True)
            for i, rec in enumerate(insights["recommendations"][:5], 1):
                st.markdown(f"""
                <div class="rec-item">
                    <span class="rec-num">0{i}</span>
                    <span>{rec}</span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # ── GAUGES ──
        st.markdown('<hr class="h-rule">', unsafe_allow_html=True)
        st.markdown('<div class="sec-label">CORE METRICS</div>', unsafe_allow_html=True)
        g1, g2, g3 = st.columns(3)

        with g1:
            st.markdown(f"""
            <div class="card" style="text-align:center;">
                <div class="card-title" style="justify-content:center;">CAREER FIT INDEX</div>
                <div class="gauge-num">{insights['career_fit']:.0f}</div>
                <div class="gauge-label">/ 100 POINTS</div>
            </div>""", unsafe_allow_html=True)

        with g2:
            st.markdown(f"""
            <div class="card" style="text-align:center;">
                <div class="card-title" style="justify-content:center;">ROLE CONFIDENCE</div>
                <div class="gauge-num">{role_conf_pct:.0f}%</div>
                <div class="gauge-label">{results['role'].upper()}</div>
            </div>""", unsafe_allow_html=True)

        with g3:
            st.markdown(f"""
            <div class="card" style="text-align:center;">
                <div class="card-title" style="justify-content:center;">SKILL DENSITY</div>
                <div class="gauge-num">{insights['skill_score']}</div>
                <div class="gauge-label">/ 10 SCORE</div>
            </div>""", unsafe_allow_html=True)

        # ── FOOTER ──
        st.markdown('<hr class="h-rule">', unsafe_allow_html=True)
        st.markdown("""
        <div class="footer">
            CAREERCAST &nbsp;<span>◆</span>&nbsp; NEURAL CAREER INTELLIGENCE &nbsp;
            <span>◆</span>&nbsp; PREDICTIONS ARE PROBABILISTIC.
            ACTUAL OUTCOMES DEPEND ON MULTIPLE EXTERNAL VARIABLES.
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="placeholder">
            <div class="placeholder-icon">⚡</div>
            <div class="placeholder-text">
                INPUT YOUR PROFILE PARAMETERS ABOVE<br>
                AND EXECUTE THE PREDICTION SEQUENCE
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
if __name__ == "__main__":
    main()