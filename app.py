"""
Salary Predictor — Streamlit App
Supports manual input OR CV/resume upload (PDF/DOCX).
Run: streamlit run app.py
"""

import io
import json
import os
import re
import numpy as np
import joblib
import streamlit as st
from html import escape
from pathlib import Path

from cv_reader import read_cv

# ── Load .env ──────────────────────────────────────────────────
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

_API_KEY     = os.environ.get("API_KEY", "") 
_MODEL       = os.environ.get("MODEL", "claude-sonnet-4-6")
_MAX_TOKENS  = int(os.environ.get("MAX_TOKENS", "300"))

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="Salary Predictor",
    page_icon="💰",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
  html, body, [data-testid="stAppViewContainer"] {
    background-color: #0a0e1a;
    color: #e0e6f0;
  }
  [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1628 60%, #091422 100%);
  }
  #MainMenu, footer, header { visibility: hidden; }
  [data-testid="stDecoration"] { display: none; }

  .hero { text-align: center; padding: 2.5rem 0 1.5rem; }
  .hero-title {
    font-family: 'Courier New', monospace;
    font-size: 2.4rem; font-weight: 700;
    letter-spacing: 0.12em; color: #00d4ff;
    text-shadow: 0 0 24px rgba(0,212,255,0.4); margin: 0;
  }
  .hero-sub {
    font-family: 'Courier New', monospace;
    font-size: 0.85rem; color: #4a7fa5;
    letter-spacing: 0.22em; text-transform: uppercase; margin-top: 0.4rem;
  }

  .metric-row { display: flex; gap: 1rem; margin: 1.6rem 0 2rem; justify-content: center; }
  .metric-card {
    background: rgba(0,212,255,0.06); border: 1px solid rgba(0,212,255,0.18);
    border-radius: 8px; padding: 0.75rem 1.4rem; text-align: center; flex: 1; min-width: 90px;
  }
  .metric-label { font-family: 'Courier New', monospace; font-size: 0.68rem; color: #4a7fa5; letter-spacing: 0.15em; text-transform: uppercase; }
  .metric-value { font-family: 'Courier New', monospace; font-size: 1.25rem; font-weight: 700; color: #00d4ff; margin-top: 0.2rem; }

  .form-card {
    background: rgba(13,22,40,0.7); border: 1px solid rgba(0,212,255,0.15);
    border-radius: 12px; padding: 2rem 2.2rem; margin-bottom: 1.5rem; backdrop-filter: blur(4px);
  }
  .form-section-title {
    font-family: 'Courier New', monospace; font-size: 0.72rem; color: #00d4ff;
    letter-spacing: 0.22em; text-transform: uppercase;
    border-bottom: 1px solid rgba(0,212,255,0.15); padding-bottom: 0.5rem; margin-bottom: 1.2rem;
  }

  /* Tab styling */
  .stTabs [data-baseweb="tab-list"] {
    background: rgba(13,22,40,0.7) !important;
    border-radius: 8px 8px 0 0 !important;
    border: 1px solid rgba(0,212,255,0.15) !important;
    border-bottom: none !important;
    gap: 0 !important;
  }
  .stTabs [data-baseweb="tab"] {
    font-family: 'Courier New', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: #4a7fa5 !important;
    padding: 0.7rem 1.5rem !important;
    border-radius: 0 !important;
  }
  .stTabs [aria-selected="true"] {
    color: #00d4ff !important;
    border-bottom: 2px solid #00d4ff !important;
    background: rgba(0,212,255,0.06) !important;
  }
  .stTabs [data-baseweb="tab-panel"] {
    background: rgba(13,22,40,0.7) !important;
    border: 1px solid rgba(0,212,255,0.15) !important;
    border-radius: 0 0 12px 12px !important;
    padding: 1.8rem 2rem !important;
  }

  label, .stSelectbox label, .stSlider label, .stNumberInput label {
    color: #8ab8d4 !important; font-family: 'Courier New', monospace !important;
    font-size: 0.8rem !important; letter-spacing: 0.08em !important; text-transform: uppercase !important;
  }
  .stSelectbox > div > div {
    background-color: #0f1e35 !important; border: 1px solid rgba(0,212,255,0.25) !important;
    color: #e0e6f0 !important; border-radius: 6px !important;
  }
  [data-testid="stSliderThumb"] { background-color: #00d4ff !important; border: 2px solid #0a0e1a !important; }

  /* File uploader */
  [data-testid="stFileUploader"] {
    background: rgba(0,212,255,0.03) !important;
    border: 1px dashed rgba(0,212,255,0.3) !important;
    border-radius: 8px !important;
  }
  [data-testid="stFileUploader"] label { color: #4a7fa5 !important; }

  /* Parsed fields info box */
  .parsed-box {
    background: rgba(0,212,255,0.04); border: 1px solid rgba(0,212,255,0.2);
    border-radius: 8px; padding: 1rem 1.4rem; margin: 1rem 0;
    font-family: 'Courier New', monospace; font-size: 0.8rem; color: #8ab8d4;
  }
  .parsed-box b { color: #00d4ff; }
  .parsed-tag {
    display: inline-block; background: rgba(0,212,255,0.1);
    border: 1px solid rgba(0,212,255,0.25); border-radius: 4px;
    padding: 0.15rem 0.5rem; margin: 0.2rem 0.2rem 0 0;
    font-size: 0.72rem; color: #00d4ff; font-family: 'Courier New', monospace;
  }

  .stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #00a8cc 0%, #00d4ff 100%);
    color: #0a0e1a; font-family: 'Courier New', monospace; font-weight: 700;
    font-size: 1rem; letter-spacing: 0.15em; text-transform: uppercase;
    border: none; border-radius: 8px; padding: 0.8rem; cursor: pointer;
    transition: all 0.2s ease; box-shadow: 0 0 20px rgba(0,212,255,0.25); margin-top: 0.5rem;
  }
  .stButton > button:hover { box-shadow: 0 0 32px rgba(0,212,255,0.5); transform: translateY(-1px); }

  .result-box {
    background: linear-gradient(135deg, rgba(0,212,255,0.08) 0%, rgba(0,168,204,0.12) 100%);
    border: 1px solid rgba(0,212,255,0.4); border-radius: 12px; padding: 2rem;
    text-align: center; margin-top: 1.5rem; box-shadow: 0 0 40px rgba(0,212,255,0.08);
  }
  .result-label { font-family: 'Courier New', monospace; font-size: 0.75rem; color: #4a7fa5; letter-spacing: 0.25em; text-transform: uppercase; }
  .result-salary { font-family: 'Courier New', monospace; font-size: 3rem; font-weight: 700; color: #00d4ff; text-shadow: 0 0 30px rgba(0,212,255,0.5); margin: 0.3rem 0; line-height: 1; }
  .result-range { font-family: 'Courier New', monospace; font-size: 0.78rem; color: #4a7fa5; margin-top: 0.5rem; }
  .result-bar-bg { background: rgba(0,212,255,0.1); border-radius: 4px; height: 6px; margin: 1rem auto; width: 80%; overflow: hidden; }
  .result-bar-fill { background: linear-gradient(90deg, #00a8cc, #00d4ff); height: 100%; border-radius: 4px; box-shadow: 0 0 8px rgba(0,212,255,0.6); }

  .footer { text-align: center; font-family: 'Courier New', monospace; font-size: 0.7rem; color: #253650; letter-spacing: 0.1em; padding: 2rem 0 1rem; }
  hr { border: none; border-top: 1px solid rgba(0,212,255,0.1); margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ── Artifact loading / retraining ──────────────────────────────
def _retrain_and_save(base: Path):
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    CSV = Path(__file__).parent / "Data.csv"
    EDU_MAP = {
        "Bachelor's": "Bachelor's Degree", "Master's": "Master's Degree",
        "phD": "PhD", "Ph.D": "PhD", "Ph.D.": "PhD",
    }
    df = pd.read_csv(CSV, encoding="utf-8-sig")
    for col in ["Age", "Years of Experience", "Salary"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.drop_duplicates(inplace=True)
    df["Education Level"] = df["Education Level"].str.strip().replace(EDU_MAP)
    df["Job Title"] = (df["Job Title"].str.strip().str.replace(r"(?i)\bJuniour\b", "Junior", regex=True))
    df = df[df["Salary"] >= 1_000]
    df.dropna(subset=["Gender"], inplace=True)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    for col in ["Age", "Years of Experience", "Salary"]:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        if ((df[col] < lo) | (df[col] > hi)).mean() * 100 < 5:
            df = df[(df[col] >= lo) & (df[col] <= hi)]
        else:
            df[col] = df[col].clip(lo, hi)
    df.reset_index(drop=True, inplace=True)

    le_g   = LabelEncoder().fit(df["Gender"])
    le_edu = LabelEncoder().fit(df["Education Level"])
    le_job = LabelEncoder().fit(df["Job Title"])
    df2 = df.copy()
    df2["Gender"]          = le_g.transform(df2["Gender"])
    df2["Education Level"] = le_edu.transform(df2["Education Level"])
    df2["Job Title"]       = le_job.transform(df2["Job Title"])
    FEATURES = ["Age", "Gender", "Education Level", "Job Title", "Years of Experience"]
    X, y = df2[FEATURES].values, df2["Salary"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    m_eval = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)
    m_eval.fit(X_tr, y_tr); yp = m_eval.predict(X_te)
    model = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(X, y)
    meta = {
        "model_name": "GradientBoosting", "feature_order": FEATURES,
        "unique_genders":    sorted(df["Gender"].unique().tolist()),
        "unique_educations": sorted(df["Education Level"].unique().tolist()),
        "unique_jobs":       sorted(df["Job Title"].unique().tolist()),
        "salary_min": float(df["Salary"].min()), "salary_max": float(df["Salary"].max()),
        "age_min": int(df["Age"].min()), "age_max": int(df["Age"].max()),
        "yoe_min": float(df["Years of Experience"].min()), "yoe_max": float(df["Years of Experience"].max()),
        "test_r2":   round(float(__import__('sklearn.metrics', fromlist=['r2_score']).r2_score(y_te, yp)), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, yp))), 2),
        "test_mae":  round(float(mean_absolute_error(y_te, yp)), 2),
        "n_train_rows": len(df),
        "salary_percentiles": np.percentile(df["Salary"], range(101)).tolist(),
    }
    base.mkdir(exist_ok=True)
    joblib.dump(model, base / "final_model.pkl"); joblib.dump(le_g,  base / "le_gender.pkl")
    joblib.dump(le_edu,base / "le_education.pkl"); joblib.dump(le_job,base / "le_job.pkl")
    joblib.dump(meta,  base / "model_meta.pkl")
    return model, le_g, le_edu, le_job, meta


@st.cache_resource
def load_artifacts():
    base = Path(__file__).parent / "model_artifacts"
    try:
        model = joblib.load(base / "final_model.pkl")
        le_g  = joblib.load(base / "le_gender.pkl")
        le_edu= joblib.load(base / "le_education.pkl")
        le_job= joblib.load(base / "le_job.pkl")
        meta  = joblib.load(base / "model_meta.pkl")
        return model, le_g, le_edu, le_job, meta
    except Exception:
        return _retrain_and_save(base)

model, le_gender, le_education, le_job, meta = load_artifacts()

MODEL_DISPLAY = {
    "GradientBoosting": "Gradient Boosting", "XGBoost": "XGBoost",
    "RandomForest": "Random Forest", "Ridge": "Ridge Regression",
    "LinearRegression": "Linear Regression",
}.get(meta.get("model_name", ""), meta.get("model_name", "ML Model"))


# ── CV text extraction ─────────────────────────────────────────
def extract_text_from_cv(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw  = uploaded_file.read()

    if name.endswith(".pdf"):
        errors = []
        # 1. pypdf
        try:
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages)
            if text.strip():
                return text
        except Exception as e:
            errors.append(f"pypdf: {e}")
        # 2. PyPDF2
        try:
            import PyPDF2
            text = "\n".join(p.extract_text() or "" for p in PyPDF2.PdfReader(io.BytesIO(raw)).pages)
            if text.strip():
                return text
        except Exception as e:
            errors.append(f"PyPDF2: {e}")
        # 3. pdfplumber
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                text = "\n".join(p.extract_text() or "" for p in pdf.pages)
            if text.strip():
                return text
        except Exception as e:
            errors.append(f"pdfplumber: {e}")
        # 4. pymupdf
        try:
            import fitz
            doc = fitz.open(stream=raw, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc)
            if text.strip():
                return text
        except Exception as e:
            errors.append(f"pymupdf: {e}")
        st.error("Could not read PDF. Install a library: `pip install pypdf`\n" + " | ".join(errors))
        return ""

    elif name.endswith(".docx"):
        try:
            import docx
            doc = docx.Document(io.BytesIO(raw))
            return "\n".join(p.text for p in doc.paragraphs)
        except Exception as e:
            st.error(f"DOCX read error: {e}")
            return ""

    elif name.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore")

    else:
        st.error("Unsupported file type. Upload PDF, DOCX, or TXT.")
        return ""


# ── CV parser — multi-provider ─────────────────────────────────
def _call_llm(api_key: str, prompt: str) -> str:
    """Route to the right SDK based on MODEL prefix."""
    m = _MODEL.lower()

    # ── Anthropic ──────────────────────────────────────────────
    if "claude" in m:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=_MODEL, max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.content[0].text.strip()

    # ── OpenAI / OpenAI-compatible ─────────────────────────────
    elif "gpt" in m or m.startswith("o1") or m.startswith("o3") or m.startswith("openai"):
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=_MODEL, max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content.strip()

    # ── Google Gemini (AI Studio) ──────────────────────────────
    elif "gemini" in m:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model_name = _MODEL.replace("gemini/", "")   # strip litellm-style prefix
        gmodel = genai.GenerativeModel(model_name)
        resp = gmodel.generate_content(prompt)
        return resp.text.strip()

    # ── Groq ───────────────────────────────────────────────────
    elif "groq" in m:
        from groq import Groq
        client = Groq(api_key=api_key)
        model_name = _MODEL.replace("groq/", "")
        resp = client.chat.completions.create(
            model=model_name, max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content.strip()

    else:
        raise ValueError(f"Unknown model provider for: {_MODEL}. Supported: claude, gpt, gemini, groq.")


def parse_cv_with_claude(cv_text: str, api_key: str, meta: dict) -> dict:
    """Extract structured fields from CV text using configured LLM."""
    edu_opts    = meta["unique_educations"]
    job_opts    = meta["unique_jobs"]
    gender_opts = meta["unique_genders"]

    prompt = f"""Extract the following fields from this CV/resume text and return ONLY a valid JSON object, no explanation, no markdown.

Fields to extract:
- age: integer (estimate from graduation year or birth year if present, else null)
- years_of_experience: integer (total professional experience in years, else null)
- gender: one of {gender_opts} or null
- education_level: the closest match from {edu_opts} or null
- job_title: the closest match from {job_opts} based on their most recent/primary role, or null

Rules:
- For job_title, pick the single best match from the list above. If none fit, return null.
- For education_level, map Bachelor/BS/BA → "Bachelor's Degree", Master/MS/MBA → "Master's Degree", PhD/Doctorate → "PhD", High School/Secondary → "High School".
- Return null for any field you cannot confidently determine.
- Return ONLY the JSON object.

CV TEXT:
\"\"\"
{cv_text[:4000]}
\"\"\"

JSON:"""

    raw = _call_llm(api_key, prompt)
    raw = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


# ── Shared prediction logic ────────────────────────────────────
MIN_START_AGE = 16  # in the data nearly everyone has at least 18 years before their career


def run_prediction(age, yoe, gender, education, job_title):
    if age - yoe < MIN_START_AGE:
        st.warning(f"{yoe} years of experience at age {age} would mean starting work at {age - yoe}. "
                   "Lower the experience or raise the age.")
        return
    try:
        g_enc   = le_gender.transform([gender])[0]
        edu_enc = le_education.transform([education])[0]
        job_enc = le_job.transform([job_title])[0]
    except ValueError as e:
        st.error(f"Encoding error: {e}")
        return

    X_input   = np.array([[age, g_enc, edu_enc, job_enc, yoe]], dtype=float)
    predicted = float(model.predict(X_input)[0])
    margin    = meta["test_mae"]
    low       = max(predicted - margin, 0)
    high      = predicted + margin
    pct       = min(max(int(np.searchsorted(meta["salary_percentiles"], predicted)), 1), 99)

    st.markdown(f"""
    <div class="result-box">
      <div class="result-label">Estimated Annual Salary</div>
      <div class="result-salary">${predicted:,.0f}</div>
      <div class="result-range">
        Give or take the average error &nbsp;·&nbsp; ${low:,.0f} – ${high:,.0f}
      </div>
      <div class="result-bar-bg">
        <div class="result-bar-fill" style="width:{pct}%"></div>
      </div>
      <div class="result-range">Higher than {pct}% of the salaries in the dataset</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("See input breakdown"):
        st.markdown(f"""
| Field | Value |
|---|---|
| Age | {age} |
| Gender | {gender} |
| Education | {education} |
| Job Title | {job_title} |
| Years of Experience | {yoe} |
| Encoded Gender | {g_enc} |
| Encoded Education | {edu_enc} |
| Encoded Job | {job_enc} |
        """)


# ── Hero ───────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <p class="hero-sub">AI-Powered Estimation</p>
  <h1 class="hero-title">SALARY PREDICTOR</h1>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="metric-row">
  <div class="metric-card"><div class="metric-label">Model R²</div><div class="metric-value">{meta['test_r2']:.3f}</div></div>
  <div class="metric-card"><div class="metric-label">Avg Error</div><div class="metric-value">${meta['test_mae']:,.0f}</div></div>
  <div class="metric-card"><div class="metric-label">RMSE</div><div class="metric-value">${meta['test_rmse']:,.0f}</div></div>
  <div class="metric-card"><div class="metric-label">Training Rows</div><div class="metric-value">{meta['n_train_rows']:,}</div></div>
</div>
""", unsafe_allow_html=True)


# ── Tabs ───────────────────────────────────────────────────────
tab_manual, tab_cv = st.tabs(["// Manual Input", "// Upload CV"])


# ── TAB 1: Manual ──────────────────────────────────────────────
with tab_manual:
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", min_value=meta["age_min"], max_value=meta["age_max"], value=30, step=1)
    with col2:
        yoe = st.slider("Years of Experience", min_value=int(meta["yoe_min"]), max_value=int(meta["yoe_max"]), value=5, step=1)

    col3, col4 = st.columns(2)
    with col3:
        gender = st.selectbox("Gender", options=meta["unique_genders"], key="m_gender")
    with col4:
        education = st.selectbox("Education Level", options=meta["unique_educations"], key="m_edu")

    _jobs = sorted(meta["unique_jobs"])
    _default_idx = _jobs.index("Software Engineer") if "Software Engineer" in _jobs else 0
    job_title = st.selectbox("Job Title", options=_jobs, index=_default_idx, key="m_job")

    if st.button("PREDICT SALARY", key="btn_manual"):
        run_prediction(age, yoe, gender, education, job_title)


# ── TAB 2: CV Upload ───────────────────────────────────────────
with tab_cv:
    st.markdown('<div class="form-section-title">// Upload Resume</div>', unsafe_allow_html=True)

    _jobs = sorted(meta["unique_jobs"])
    CV_WIDGETS = ["cv_age", "cv_yoe", "cv_gender", "cv_edu", "cv_job"]

    uploaded = st.file_uploader(
        "Drop your CV here",
        type=["pdf", "docx", "txt"],
        help="PDF, DOCX, or plain text",
        key="cv_upload"
    )

    # Parse CV only when a new file is uploaded (track by filename)
    if uploaded:
        file_id = uploaded.name + str(uploaded.size)
        if st.session_state.get("cv_file_id") != file_id:
            with st.spinner("Reading CV..."):
                cv_text = extract_text_from_cv(uploaded)
            if cv_text.strip():
                parsed = None
                if _API_KEY:
                    with st.spinner("Extracting profile with AI..."):
                        try:
                            parsed = parse_cv_with_claude(cv_text, _API_KEY, meta)
                        except Exception as e:
                            print(f"AI extraction failed, using the built-in reader: {type(e).__name__}")
                if not isinstance(parsed, dict):
                    parsed = read_cv(cv_text, meta["unique_jobs"])
                # A new CV replaces the values the last one left in the form
                for k in CV_WIDGETS:
                    st.session_state.pop(k, None)
                st.session_state["cv_parsed"]  = parsed
                st.session_state["cv_file_id"] = file_id
            else:
                st.session_state.pop("cv_parsed", None)
                st.warning("No text found in this file. A scanned CV is a picture; upload one with selectable text.")

    # Show form if we have parsed data
    if uploaded and st.session_state.get("cv_parsed"):
        parsed = st.session_state["cv_parsed"]

        # Tags summary
        tags_html = ""
        field_labels = {
            "age": "Age", "years_of_experience": "Experience",
            "gender": "Gender", "education_level": "Education", "job_title": "Job Title"
        }
        for k, label in field_labels.items():
            v = parsed.get(k)
            if v is not None:
                tags_html += f'<span class="parsed-tag">✓ {label}: {escape(str(v))}</span>'
            else:
                tags_html += f'<span class="parsed-tag" style="opacity:0.4">? {label}: not found</span>'
        st.markdown(f'<div class="parsed-box"><b>Extracted from CV</b><br><br>{tags_html}</div>', unsafe_allow_html=True)
        st.markdown('<div class="form-section-title" style="margin-top:1.2rem">// Confirm or Adjust</div>', unsafe_allow_html=True)

        # Resolve defaults from parsed values
        cv_age = max(meta["age_min"], min(meta["age_max"], int(parsed["age"] if parsed.get("age") is not None else 30)))
        cv_yoe = max(int(meta["yoe_min"]), min(int(meta["yoe_max"]), int(parsed["years_of_experience"] if parsed.get("years_of_experience") is not None else 5)))
        cv_gender = parsed.get("gender") if parsed.get("gender") in meta["unique_genders"] else meta["unique_genders"][0]
        cv_edu    = parsed.get("education_level") if parsed.get("education_level") in meta["unique_educations"] else meta["unique_educations"][0]
        cv_job    = parsed.get("job_title") if parsed.get("job_title") in _jobs else (_jobs[_jobs.index("Software Engineer")] if "Software Engineer" in _jobs else _jobs[0])

        # Write defaults into session_state so widgets pick them up
        for key, val in [
            ("cv_age", cv_age), ("cv_yoe", cv_yoe),
            ("cv_gender", cv_gender), ("cv_edu", cv_edu), ("cv_job", cv_job)
        ]:
            if key not in st.session_state:
                st.session_state[key] = val

        col1, col2 = st.columns(2)
        with col1:
            cv_age_in = st.slider("Age", min_value=meta["age_min"], max_value=meta["age_max"], step=1, key="cv_age")
        with col2:
            cv_yoe_in = st.slider("Years of Experience", min_value=int(meta["yoe_min"]), max_value=int(meta["yoe_max"]), step=1, key="cv_yoe")

        col3, col4 = st.columns(2)
        with col3:
            cv_gender_in = st.selectbox("Gender", options=meta["unique_genders"], key="cv_gender")
        with col4:
            cv_edu_in = st.selectbox("Education Level", options=meta["unique_educations"], key="cv_edu")

        cv_job_in = st.selectbox("Job Title", options=_jobs, key="cv_job")

        if st.button("PREDICT SALARY", key="btn_cv"):
            run_prediction(cv_age_in, cv_yoe_in, cv_gender_in, cv_edu_in, cv_job_in)

    elif not uploaded:
        # Clear parsed state when file is removed
        st.session_state.pop("cv_parsed",  None)
        st.session_state.pop("cv_file_id", None)
        for k in CV_WIDGETS:
            st.session_state.pop(k, None)
        st.markdown("""
        <div style="text-align:center; padding: 2rem 0; font-family: 'Courier New', monospace; color: #4a7fa5; font-size: 0.82rem; letter-spacing: 0.1em;">
          Upload a PDF, DOCX, or TXT resume.<br><br>
          Your profile is read from it and fills in the form.<br>
          You can review and adjust before predicting.
        </div>
        """, unsafe_allow_html=True)


# ── Footer ─────────────────────────────────────────────────────
st.markdown(f"""
<div class="footer">
  {MODEL_DISPLAY} · scikit-learn · Built with Streamlit
</div>
""", unsafe_allow_html=True)