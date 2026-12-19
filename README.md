# Swiggy Care Copilot

## Overview

The **Swiggy Care Copilot** is an end-to-end Python repository that helps food-delivery care managers act before a customer complains, route every incoming ticket to the right queue, and answer care-policy questions grounded strictly in the policy handbook. It is built as a single connected system across six parts:

* **Part A:** Synthetic data generation, audit, cleaning, and feature engineering (`src/data.py`, `src/features.py`).
* **Part B:** Customer segmentation, refund-risk modelling, tuning, cost-based thresholding, fairness check, and model versioning (`src/segments.py`, `src/train.py`, `src/predict.py`).
* **Part C:** Ticket text cleaning, TF-IDF + Logistic Regression baseline, and PyTorch MLP over `all-MiniLM-L6-v2` sentence embeddings (`src/text.py`).
* **Part D:** Policy handbook chunking (`P01`–`P12`), manual cosine-similarity retrieval, prompt builder, and deterministic `mock_llm` with out-of-scope refusal (`src/rag.py`, `src/llm.py`, `prompts/system_prompt.md`).
* **Part E:** Tool-using care agent with a Perceive–Reason–Act–Observe loop, three-part conversation memory (`MAX_CONTEXT_TOKENS = 150`), and input validation (`src/tools.py`, `src/memory.py`, `src/agent.py`).
* **Part F:** FastAPI serving (`GET /health`, `POST /predict-risk`, `POST /triage`, `POST /ask`), batch vs. real-time benchmarking, timed request logs, and this model card (`app.py`, `docs/api_log.md`).

All data in this repository is **synthetic**, produced by `src/generate_data.py` with fixed seed `2604`. No real customer data, paid APIs, or secret keys are used anywhere.

## Setup

Create and activate a local Python virtual environment, then install the pinned dependencies from `requirements.txt`:

```powershell
python -m venv C:\my_env
C:\my_env\Scripts\Activate.ps1
pip install -r requirements.txt
```

All dependencies are free and open source and run on a laptop CPU. The embedding model (`all-MiniLM-L6-v2`) is downloaded once from the public Hugging Face hub and cached locally.

## How to reproduce

Run the following commands in order from the repository root (`C:\swiggy-care-copilot`):

```powershell
# 1. Generate synthetic raw data (orders.csv, tickets.csv, policies.md)
python src/generate_data.py

# 2. Part A: Audit, clean orders, and engineer features
python -m src.data
python -m src.features

# 3. Part B: Customer segmentation and refund-risk model training/versioning
python -m src.segments
python -m src.train

# 4. Part C: Ticket text cleaning and classification
python -m src.text

# 5. Part D: Build policy vector store, run retrieval eval & hallucination check
python -m src.rag
python -m src.llm

# 6. Part E: Run 8 single-message scenarios & 12-turn scripted agent session
python -m src.agent

# 7. Part F: Start the local FastAPI server
uvicorn app:app --reload --port 8000
```

## Repository layout

```text
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py                          # Part F (FastAPI server)
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md (unchanged generator output)
│   └── processed/                  # orders_clean.csv, orders_features.csv, orders_model.csv,
│                                   # customer_segments.csv, policy_store.json, orders_risk_scored.csv
├── notebooks/                      # optional exploration, not graded
├── src/
│   ├── generate_data.py            # synthetic data generator (seed 2604, unchanged)
│   ├── data.py                     # Part A
│   ├── features.py                 # Part A
│   ├── segments.py                 # Part B
│   ├── train.py                    # Part B
│   ├── predict.py                  # Parts B and F
│   ├── text.py                     # Part C
│   ├── rag.py                      # Part D
│   ├── llm.py                      # Part D (prompt builder & deterministic mock_llm)
│   ├── tools.py                    # Part E
│   ├── memory.py                   # Part E
│   └── agent.py                    # Part E
├── models/                         # serialized models and models/model_registry.md
├── prompts/
│   └── system_prompt.md            # Part D
└── docs/
    ├── data_audit.md               # Part A
    ├── eda_findings.md             # Part A
    ├── modelling_report.md         # Part B
    ├── text_report.md              # Part C
    ├── rag_report.md               # Part D
    ├── agent_report.md             # Part E
    └── api_log.md                  # Part F
```

## Versions used

* **Python:** 3.13 (CPU-only, Windows 11)
* **NumPy / pandas / scikit-learn / XGBoost / PyTorch / sentence-transformers / FastAPI / uvicorn / joblib:** exact pinned versions are recorded in `requirements.txt`.
* **Raw data counts (`python src/generate_data.py`):** `orders.csv` `(4080, 21)`, `tickets.csv` `(900, 4)`, `policies.md` (`12` policies: `P01`–`P12`).

## Results summary

| Component | Metric | Value | Source Report |
|---|---|---:|---|
| **Part B Champion (`model_v2.pkl`)** | Test ROC AUC / F1 / Threshold | `0.7909` / `0.3168` / `0.2` | `docs/modelling_report.md` |
| **Part C Classifier 1 (`ticket_tfidf_v1.pkl`)** | Test Macro-F1 | `0.9500` | `docs/text_report.md` |
| **Part C Classifier 2 (`ticket_mlp_v1.pt`)** | Test Macro-F1 | `0.9779` | `docs/text_report.md` |
| **Part D Section Chunker (`P01`–`P12`)** | hit@1 / hit@3 | `10/12 (83.3%)` / `11/12 (91.7%)` | `docs/rag_report.md` |
| **Part D Fixed-Size Chunker (200 chars)** | hit@1 / hit@3 | `10/12 (83.3%)` / `11/12 (91.7%)` | `docs/rag_report.md` |
| **Part D Keyword Baseline** | hit@1 / hit@3 | `4/12 (33.3%)` / `9/12 (75.0%)` | `docs/rag_report.md` |
| **Part D Hallucination Check (`MIN_SCORE=0.35`)** | In-scope cited / Out-of-scope refused | `8/12` (3 wrongly refused) / `3/3` | `docs/rag_report.md` |
| **Part E Agent Evaluation** | 8 Scenarios / 12-Turn Scripted Session | `8/8 passed` / `Turn 3, 11, 12 verified` | `docs/agent_report.md` |
| **Part F Batch vs. Real-Time** | `predict_batch` vs `predict_one` per order | `0.0819 ms` vs `58.477 ms` (diff `0.00e+00`) | `docs/api_log.md` |

## Model card

* **Intended use:** Internal care-operations decision support to flag orders with elevated refund risk, route incoming support tickets to the right queue, and provide policy-grounded answers with citations (`[P01]`–`[P12]`).
* **Data:** Synthetic dataset generated by `src/generate_data.py` (seed `2604`): 4,080 raw order rows (4,000 unique orders, 1,048 customers, 10.675% refund rate), 900 balanced tickets across 6 categories, and 12 care policies. It imitates food-delivery care patterns and is **not** real Swiggy data.
* **Metrics:** Reported in `docs/modelling_report.md`, `docs/text_report.md`, `docs/rag_report.md`, and summarized above. Decision threshold `RISK_THRESHOLD = 0.2` was selected using the asymmetric cost model (false positive = INR 15, false negative = INR 120).
* **Fairness findings:** Evaluated on `city_tier` (`Metro` vs. `Tier-2`) at `RISK_THRESHOLD = 0.2` in `docs/modelling_report.md` (demographic parity, recall, and precision gaps reported; treated as indicative due to the small Tier-2 positive count in the test split).
* **Known limitations:** Synthetic data does not capture real-world seasonality, adversarial fraud, or free-text nuance outside the six ticket templates; `MIN_SCORE = 0.35` conservatively refuses 3 of 12 in-scope policy queries to guarantee 3/3 out-of-scope refusals; `mock_llm` is deterministic and extracts only the first context chunk rather than synthesizing across multiple chunks.
* **Human-oversight rule:** Orders flagged as `high_risk = True` (`prob >= 0.2`) and all automatic refund rejections must be reviewed by a human care executive before final action (per policy `P12`).

## Monitoring and retraining

| Signal | What to Monitor | Concrete Retraining / Action Trigger |
|---|---|---|
| **Refund rate drift** | Weekly actual `refund_requested` rate vs. training baseline (`10.675%`) | Trigger investigation and retraining if the rolling 4-week refund rate shifts by more than **±2.0 percentage points** |
| **Delivery delay distribution** | Mean / 90th-percentile `delay_min` across `Metro` and `Tier-2` | Trigger feature audit and retraining if median or p90 delay shifts by more than **20%** or **Population Stability Index (PSI) > 0.2** |
| **Ticket category mix** | Share of incoming tickets across the 6 queues (`late_delivery`, etc.) | Trigger text-classifier retraining if any category share shifts by more than **±10 percentage points** or an emerging complaint cluster exceeds **5%** of volume |

## Versioning

* **Tracked in Git:** Source code (`src/`, `app.py`), configuration (`requirements.txt`, `prompts/system_prompt.md`), written reports (`docs/*.md`, `README.md`, `models/model_registry.md`), and small reproducible scripts (`src/generate_data.py`).
* **Data & Model Version Control (e.g., DVC):** Larger generated datasets (`data/processed/*.csv`, `data/processed/policy_store.json`) and serialized model binaries (`models/model_v1.pkl`, `models/model_v2.pkl`, `models/segmenter.pkl`, `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt`).
* **Why code alone is not enough:** A model trained on one data version cannot be reproduced from code alone because learned parameters, scalers, encoders, and evaluation metrics depend directly on the exact training rows, feature distributions, and class balance present in that snapshot of the data.

## Responsible AI checklist

| # | Item | Status | Evidence |
|---:|---|---|---|
| 1 | Data representativeness | **Met** | Synthetic generator (`src/generate_data.py`) covers 10 cities (`Metro` & `Tier-2`), 6 cuisines, 4 payment modes, and 6 balanced ticket categories; synthetic limitation stated in Model card. |
| 2 | Missing data and outliers handled | **Met** | `docs/data_audit.md` and `src/data.py` (`clean_orders` removes 80 exact duplicates, imputes missing `restaurant_rating` and `customer_age`, flags IQR outliers with `is_high_value_order`). |
| 3 | Bias evaluated on all groups | **Met** | `docs/modelling_report.md` (fairness check comparing `Metro` vs. `Tier-2` on demographic parity, recall, and precision). |
| 4 | Stability under cross-validation | **Met** | `docs/modelling_report.md` (5-fold stratified CV ROC AUC mean and standard deviation for all models). |
| 5 | Explainability | **Met** | `docs/modelling_report.md` (L1/L2 coefficients, random forest impurity & permutation importance), `docs/rag_report.md` (`[P01]`–`[P12]` citations), and `docs/agent_report.md` (`trace` log). |
| 6 | Privacy | **Met** | 100% synthetic data; no real customer PII, secrets, or API keys stored in the repository. |
| 7 | Human oversight for high-risk decisions | **Met** | Model card human-oversight rule and policy `P12` require human review before any automatic rejection of high-risk orders. |
| 8 | Continuous monitoring | **Met** | README `Monitoring and retraining` section defines three concrete signals with quantitative retraining triggers. |