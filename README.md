# ChurnGuard — Explainable Customer Churn Prediction

**Predicting which customers will leave, explaining why, and quantifying exactly what it's worth to act.**

🔗 **Live App:** [churn-frontend-pzco.onrender.com](https://churn-frontend-pzco.onrender.com)
🔗 **API Docs:** [churn-api-yxba.onrender.com/docs](https://churn-api-yxba.onrender.com/docs)

> ⚠️ Hosted on Render's free tier — the first request may take 30–60 seconds while the service wakes up from a cold start.

---

## The Business Problem

Subscription businesses lose significant recurring revenue to customer churn every year, and by the time a customer cancels, it's already too late to intervene. The real challenge isn't just predicting *who* will churn — it's answering three questions that actually drive business decisions:

1. **Which customers are at risk, before they leave?**
2. **Why are they at risk** — so retention teams know what to actually fix or offer?
3. **Is it worth acting on?** Every retention offer costs money, and every missed churner costs revenue — so *which threshold of "risk" justifies action?*

Most churn prediction projects stop at the first question. ChurnGuard is built to answer all three, using a real cost-benefit framework rather than a default 50% probability cutoff.

---

## Key Result

By optimizing the model's decision threshold against real business costs — rather than using the default 0.5 cutoff — this project identified a threshold that **increased projected net retention value by $33,200 (+10.8%)** on the test set alone, using the exact same trained model.

| | Default Threshold (0.50) | Optimized Threshold (0.17) |
|---|---|---|
| Churners caught (Recall) | 82% | 97.6% |
| Precision | 52% | 37% |
| **Net Business Value** | $307,200 | **$340,400** |

This is the core insight the project demonstrates: **model accuracy and business value are not the same thing**, and the gap between them is worth real money.

---

## How It Works

### 1. Data & Feature Engineering
Built on the IBM Telco Customer Churn dataset (7,043 customers). Key engineering steps:
- Cleaned and imputed missing billing data
- Collapsed redundant service categories (e.g., "No internet service" → "No") to remove encoding noise
- Engineered tenure cohorts to capture non-linear churn risk by customer lifecycle stage

### 2. Modeling
- Baseline: Logistic Regression (ROC-AUC 0.841)
- Final model: XGBoost, tuned via `RandomizedSearchCV` with stratified cross-validation (**ROC-AUC 0.844**)
- Both wrapped in a single `scikit-learn` Pipeline (preprocessing + model as one object) to guarantee identical behavior between training and live prediction — eliminating train/serve skew.

### 3. Business-Optimized Decision Threshold
Rather than defaulting to a 0.5 classification cutoff, the threshold was chosen to **maximize expected dollar value**, based on:
- Average customer lifetime value: $1,200
- Cost of a retention offer: $100
- Cost of a missed churner: full lost LTV ($1,200) — **12x** more expensive than a wasted offer

This asymmetry justifies a lower threshold (0.17) that deliberately favors catching more true churners, even at the cost of more false positives — a real reflection of how retention teams should actually operate.

### 4. Explainability (SHAP)
Every prediction is explainable, not just accurate. SHAP analysis identifies the model's top churn drivers:

1. **Contract type** — month-to-month customers are the highest-risk segment by a wide margin
2. **Tenure** — churn risk drops sharply as customer lifetime increases
3. **Internet service type** — fiber optic customers show elevated risk (likely price-driven)
4. **Payment method** — electronic check users churn more than automatic payment users
5. **Monthly charges** — higher bills correlate with higher churn risk

Beyond global patterns, SHAP also explains *individual* predictions — enabling retention teams to see exactly why a specific customer is flagged, and what lever would reduce their risk.

### 5. Deployment
- **FastAPI** backend serves real-time predictions via a `/predict` endpoint, with request validation and auto-generated docs
- **Streamlit** frontend provides an interactive form for exploring "what-if" scenarios
- Both deployed as independent services on **Render**

---

## Architecture

```
Raw Customer Data
       │
       ▼
 features.py  ──▶  shared feature engineering (used identically at train + inference)
       │
       ▼
 train.py  ──▶  sklearn Pipeline (preprocessing + XGBoost) ──▶ churn_pipeline.pkl
       │
       ▼
 predict.py  ──▶  loads model, applies same features, returns probability
       │
       ▼
 FastAPI (/predict) ◀──── Streamlit frontend (user-facing form)
```

---

## Project Structure

```
customer_churn_DS/
├── data/                       # Raw dataset
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb       # LR baseline, XGBoost + tuning
│   └── 04_threshold_optimization.ipynb  # Cost-benefit analysis, SHAP
├── src/
│   ├── features.py             # Shared feature engineering logic
│   ├── train.py                # Model training pipeline
│   └── predict.py              # Inference logic
├── models/
│   └── churn_pipeline.pkl      # Trained model (preprocessing + XGBoost)
├── app/
│   ├── main.py                 # FastAPI app
│   ├── schemas.py              # Request/response validation
│   └── streamlit_app.py        # Interactive frontend
├── reports/
│   ├── figures/                # SHAP plots, threshold curves
│   └── business_impact.md      # Full write-up of business findings
├── render.yaml                 # Deployment config
└── requirements.txt
```

---

## Tech Stack

**Modeling & Analysis:** Python, pandas, scikit-learn, XGBoost, SHAP
**Serving:** FastAPI, Pydantic
**Frontend:** Streamlit
**Deployment:** Render

---

## Running Locally

```bash
# Clone the repo
git clone https://github.com/Manas-singh14/ChurnGaurd.git
cd ChurnGaurd

# Install dependencies
pip install -r requirements.txt

# Start the API (Terminal 1)
uvicorn app.main:app --reload

# Start the frontend (Terminal 2)
streamlit run app/streamlit_app.py
```

Visit `http://localhost:8501` for the app, or `http://localhost:8000/docs` to test the API directly.

---

## What This Project Demonstrates

- **End-to-end ownership**: raw data → EDA → feature engineering → modeling → explainability → deployed product
- **Business framing over pure metrics**: optimizing for dollar impact, not just AUC
- **Model interpretability**: SHAP-driven insight into *why* the model makes each decision, not just *what* it predicts
- **Production-minded engineering**: shared preprocessing logic between training and serving (via a single `features.py` module) to prevent train/serve skew — a real failure mode in deployed ML systems
- **Full deployment**: a working, publicly accessible API and UI, not just a notebook

---

*Built by Manas Singh — [GitHub](https://github.com/Manas-singh14)*
