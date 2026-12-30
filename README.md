<p align="center">
  <img src="docs/banner.svg" alt="A predicted data scientist salary climbs from $98,100 with no experience to $209,900 after 18 years" width="100%" />
</p>

<p align="center">
  <a href="https://salary-prediction-app1.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit%20App-00d4ff?style=for-the-badge&logo=streamlit&logoColor=060c12" alt="Live Streamlit Demo" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/XGBoost-Test%20R%C2%B2%200.922-f59e0b?style=for-the-badge&logo=xgboost&logoColor=060c12" alt="XGBoost Test R2 0.922" />
  <img src="https://img.shields.io/badge/Job%20Titles-206%20Roles-34d399?style=for-the-badge" alt="206 Job Titles" />
  <img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge" alt="MIT License" />
</p>

<h3 align="center">
  End-to-end machine learning regression pipeline and interactive Streamlit web application<br/>
  for compensation estimation with held-out confidence intervals and optional AI resume parsing.
</h3>

<p align="center">
  <a href="https://salary-prediction-app1.streamlit.app/"><strong>Launch Live App</strong></a> ·
  <a href="#pipeline-architecture">Pipeline Architecture</a> ·
  <a href="#model-benchmarks">Model Benchmarks</a> ·
  <a href="#streamlit-application">Streamlit App &amp; CV Parser</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

---

## Overview

**Salary Prediction** estimates annual compensation from five structured professional features — **Age**, **Gender**, **Education Level**, **Job Title** (206 normalized roles), and **Years of Experience** — backed by a 10-step reproducible training pipeline (`train_and_test.ipynb` / `Train_and_Test.py`) and served through a dark-themed Streamlit interface (`app.py`).

### Key Capabilities

- **Automated 4-Model Benchmark** — Trains and compares **XGBoost**, **Gradient Boosting**, **Random Forest**, and **Linear Regression** on identical train/test splits, automatically selecting and persisting the top-performing model (**XGBoost**, Test R² `0.9223`).
- **Calibrated Confidence Ranges** — Displays every point prediction alongside an empirical `±1 Test MAE` (`±9,411`) interval and a dataset percentile indicator bar.
- **206 Normalized Job Titles** — Covers 206 cleaned professional roles across 4 canonical education tiers (`High School`, `Bachelor's Degree`, `Master's Degree`, `PhD`).
- **Dual Input Modes (Manual + AI Resume Parsing)** — Users can enter profile attributes manually or upload a **PDF / DOCX / TXT** resume for optional LLM-assisted field extraction supporting **Anthropic Claude**, **OpenAI GPT**, **Google Gemini**, and **Groq** via user-supplied API keys.
- **Transparent Diagnostics** — Includes an interactive input-breakdown panel showing both raw inputs and label-encoded model features.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Data.csv<br/>100,000 Raw Rows"] --> B["Deduplication &amp; Cleaning<br/>95,067 Rows<br/>(Edu &amp; Title Norm + Floor)"]
    B --> C["IQR Outlier Filtering<br/>90,084 Clean Rows"]
    C --> D["80/20 Split<br/>72,067 Train / 18,017 Test"]
    D --> E["4-Model Benchmark<br/>LR · RF · GB · XGBoost"]
    E --> F["Best Model Selection<br/>XGBoost (Test R² 0.9223)"]
    F --> G["Full-Data Refit &amp; Export<br/>model_artifacts/*.pkl"]
    G --> H["Streamlit App (app.py)<br/>Manual Form + Optional AI CV Parser"]
```

---

## Dataset & Cleaning Summary

The active training pipeline ingests **`Data.csv`** (**100,000 rows × 6 columns**).

> [!NOTE]
> **Dataset Provenance:** Original upstream provenance for `Data.csv` is not documented in this repository. An earlier 6,704-row sample (`Salary_Data.csv`) also exists in the repository, while `train_and_test.ipynb`, `Train_and_Test.py`, and `app.py` all operate on `Data.csv`.

| Pipeline Stage | Row Count | Cleaning Action Applied |
| :--- | ---: | :--- |
| **1. Raw Ingestion (`Data.csv`)** | 100,000 | Load 6 features (`Age`, `Gender`, `Education Level`, `Job Title`, `Years of Experience`, `Salary`) and enforce numeric types |
| **2. Exact Deduplication** | 95,071 | Removed **4,929 exact duplicate rows** (`4.93%`) |
| **3. Normalization & Floor** | 95,067 | Normalized education variants into 4 canonical levels, fixed title typos (`Juniour` → `Junior`), removed **4 rows** with salary `< 1,000` (0 missing values) |
| **4. IQR Outlier Filtering** | **90,084** | Applied `1.5 × IQR` filtering across `Age` (2,372), `Years of Experience` (1,413), and `Salary` (1,198) |

**Cleaned Feature Domains (`model_meta.pkl`):**
- **Age:** `19` – `50` years
- **Years of Experience:** `0` – `23` years
- **Gender:** `Female`, `Male`
- **Education Level:** `High School`, `Bachelor's Degree`, `Master's Degree`, `PhD`
- **Job Title:** **206** unique titles
- **Salary Range:** `30,000` – `282,714`

---

## Model Benchmarks

All four candidate regressors were evaluated on the exact same held-out test set (**18,017 rows**, 20% split from 90,084 cleaned records).

### Candidate Comparison

| Model | Train R² | Test R² | Overfit Gap (R²) | Test RMSE | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (`XGBRegressor`)** | `0.9269` | **`0.9223`** | `0.0046` | **`12,389.20`** | **Selected** |
| Gradient Boosting (`GradientBoostingRegressor`) | `0.9267` | `0.9222` | `0.0045` | `12,403.65` | Runner-up |
| Random Forest (`RandomForestRegressor`) | `0.9485` | `0.9136` | `0.0349` | `13,069.38` | Higher variance |
| Linear Regression (`LinearRegression`) | `0.5817` | `0.5767` | `0.0050` | `28,926.23` | Linear baseline |

### Final XGBoost Performance vs. Mean Baseline

| Metric | Baseline (Mean Predictor) | XGBoost (Held-Out Test) | Relative Improvement |
| :--- | :---: | :---: | :---: |
| **R² Score** | `-0.0000` | **`0.9223`** | **`+0.9224`** |
| **MAE** | `35,999.92` | **`9,410.86`** | **`−73.9%`** |
| **RMSE** | `44,457.79` | **`12,389.20`** | **`−72.1%`** |
| **MSE** | `1,976,495,343.93` | **`153,492,224.00`** | **`−92.2%`** |

After evaluation, the winning **XGBoost** configuration (`n_estimators=200`, `max_depth=4`, `learning_rate=0.1`) is refit on all **90,084 cleaned rows** and exported to `model_artifacts/final_model.pkl` alongside the label encoders and evaluation metadata.

---

## Streamlit Application

Launch the live deployment at **[salary-prediction-app1.streamlit.app](https://salary-prediction-app1.streamlit.app/)** or run locally via `streamlit run app.py`.

### 1. Manual Profile Mode (`// Manual Input`)
- Interactive sliders for **Age** and **Years of Experience** constrained to verified training bounds.
- Selectors for **Gender**, **Education Level**, and all **206 Job Titles**.
- Real-time salary estimate, `±1 MAE` band, the share of dataset salaries below the estimate, and expandable raw/encoded input table.
- Refuses impossible careers, such as 23 years of experience at age 20.

### 2. Resume Parsing (`// Upload CV`)
- Extracts raw text from uploaded **PDF** (`pypdf`, `PyPDF2`, `pdfplumber`, or `pymupdf`), **DOCX** (`python-docx`), or **TXT** files.
- Works without any key: `cv_reader.py` finds the job title, education, experience, age and gender written in the CV.
- With a valid key, routes structured JSON extraction to your chosen LLM provider based on the `MODEL` prefix configured in `.env`, then pre-fills editable controls so you can review and adjust fields before running XGBoost inference:

| Provider | Example `MODEL` Value | SDK Used |
| :--- | :--- | :--- |
| **Anthropic** | `claude-sonnet-4-6` | `anthropic` |
| **OpenAI** | `gpt-4o-mini` | `openai` |
| **Google Gemini** | `gemini/gemini-2.0-flash` | `google-generativeai` |
| **Groq** | `groq/llama-3.3-70b-versatile` | `groq` |

> [!TIP]
> **Manual input works completely offline with zero API keys.** A key only makes CV reading smarter; if it is missing or rejected, the built-in reader takes over.

---

## Project Structure

```text
Salary-Prediction/
├── app.py                     # Streamlit web application (Manual Form + CV upload)
├── cv_reader.py               # Reads the form fields out of a CV without any AI service
├── test_app.py                # Tests for the app and the CV reader (`python -m pytest`)
├── train_and_test.ipynb       # 10-step ML training, EDA, and evaluation notebook
├── Train_and_Test.py          # Standalone script version of the training pipeline
├── Data.csv                   # Active training dataset (100,000 rows × 6 columns)
├── Salary_Data.csv            # Earlier 6,704-row sample dataset
├── requirements.txt           # Python dependencies
├── docs/
│   └── banner.svg             # Animated hero banner
├── model_artifacts/
│   ├── final_model.pkl        # Trained XGBoost regressor (refit on 90,084 clean rows)
│   ├── le_gender.pkl          # LabelEncoder — Gender (2 classes)
│   ├── le_education.pkl       # LabelEncoder — Education Level (4 classes)
│   ├── le_job.pkl             # LabelEncoder — Job Title (206 classes)
│   └── model_meta.pkl         # Feature bounds, class lists, and held-out test metrics
├── imgs/                      # EDA and outlier visualizations
└── outputs/                   # Model comparison, learning curves, residuals & fit plots
```

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/MohameedAlaa/Salary-Prediction.git
cd Salary-Prediction
pip install -r requirements.txt
```

### 2. (Optional) Configure AI CV Parsing

Create a `.env` file in the repository root **only** if you want an AI model to read uploaded CVs:

```env
API_KEY=your_provider_api_key_here
MODEL=claude-sonnet-4-6
MAX_TOKENS=300
```

### 3. Run the Training Pipeline (Optional)

Pre-built artifacts are included in `model_artifacts/`. To reproduce training and regenerate all plots and `.pkl` artifacts from scratch:

```bash
# Execute the standalone training script
python Train_and_Test.py

# Or run the Jupyter notebook interactively
jupyter notebook train_and_test.ipynb
```

### 4. Launch the Streamlit App

```bash
streamlit run app.py
```

---

## License

This project is released under the **MIT License**.
