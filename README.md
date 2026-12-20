# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an AI/ML customer-support project that predicts refund risk, classifies support tickets, retrieves policy information, and supports customer-care conversations through a tool-using agent and FastAPI service.

The project uses synthetic data and locally executed models. It does not make automatic refund decisions.

## Setup

### Requirements

- Python 3.12
- Git
- Google Colab or a compatible Python environment

### Installation

Clone the repository using Git and move into the project directory.

Install the pinned dependencies with `python -m pip install -r requirements.txt`.

Download the required NLTK resources: stopwords, wordnet and omw-1.4.

The sentence-transformer workflow uses `all-MiniLM-L6-v2`.

## How to reproduce

Execute the workflows from the repository root in this order.

1. Generate synthetic data using `python -m src.generate_data`.
2. Audit and clean orders using `src/data.py` functions `read_orders`, `audit_orders` and `clean_orders`.
3. Generate engineered features using `src/features.py` and `build_features`.
4. Run customer segmentation using `python -m src.segments`.
5. Train refund-risk models using `python -m src.train`.
6. Run the ticket-classification workflow implemented in `src/text.py` and `src/train_text.py`.
7. Build policy chunks and embeddings using `src/rag.py` and `build_chunk_stores`.
8. Run retrieval and grounded policy answering using `src/rag.py` and `src/llm.py`.
9. Validate customer-care tools, memory and agent using `src/tools.py`, `src/memory.py` and `src/agent.py`.
10. Start the API using `python -m uvicorn app:app --host 127.0.0.1 --port 8000`.

API documentation is available at `http://127.0.0.1:8000/docs`.

The repository includes generated datasets and model artifacts. Reproducing all results requires the corresponding workflow execution and required model files.

## Repository layout

- `app.py` — FastAPI application.
- `requirements.txt` — pinned dependencies.
- `data/raw/` — raw orders, tickets and policy data.
- `data/processed/` — cleaned data, features, predictions and evaluation outputs.
- `docs/` — data, modelling, text, RAG, agent and API reports.
- `models/` — trained models and model registry.
- `prompts/` — agent system prompt.
- `src/` — data preparation, modelling, prediction, retrieval, tools, memory and agent modules.
- `tests/` — project tests.

## Versions used

| Package | Version |
|---|---|
| Python | 3.12 |
| FastAPI | 0.168.1 |
| Uvicorn | 0.58.0 |
| Pydantic | 2.14.4 |
| Pandas | 2.2.3 |
| NumPy | 2.4.6 |
| Scikit-learn | 1.6.1 |
| XGBoost | 3.4.1 |
| Joblib | 1.6.0 |
| NLTK | 3.10.4 |
| Sentence Transformers | 5.7.0 |
| PyTorch | 2.14.1 |

Exact dependency pins are maintained in `requirements.txt`.

## Results summary

### Part A — Data preparation

- 4,080 raw order records generated.
- 900 support tickets generated.
- 4,000 cleaned order records.
- 40 engineered model features.

### Part B — Segmentation and refund risk

- Selected K-Means cluster count: 3.
- Silhouette score: 0.7000.
- Selected refund-risk model: tuned XGBoost Model v2.
- Test ROC-AUC: 0.791082.
- Test F1: 0.361905.
- Test average precision: 0.486215.
- Prediction threshold: 0.20.

### Part C — Ticket classification

| Classifier | Macro-F1 |
|---|---:|
| TF-IDF + Logistic Regression | 0.988887 |
| MiniLM + PyTorch MLP | 0.977866 |

The held-out test set contained 180 tickets. Four distinct tickets were misclassified by at least one classifier.

### Part D — Policy retrieval

- Section-based semantic Hit@1: 83.33%.
- Section-based semantic Hit@3: 91.67%.
- Out-of-scope refusal evaluation: 3/3 passed.

### Part E — Customer-care agent

- Four customer-care tools implemented.
- Conversation buffer, key facts and vector memory implemented.
- Eight scripted validation scenarios passed.

### Part F — API

- Health, refund-risk, ticket-triage and customer-question endpoints implemented.
- Successful and invalid requests tested.
- Single-order and batch prediction probabilities matched in the 20-order consistency check, with maximum absolute difference 0.0.

Detailed results are available in the `docs/` directory.

## Model card

### Intended use

The refund-risk model helps customer-care teams prioritise orders that may require additional review.

### Models

- Model v1: Logistic Regression.
- Model v2: Tuned XGBoost.
- Ticket classification: TF-IDF with Logistic Regression and MiniLM with PyTorch MLP.

### Training data

Synthetic order and support-ticket datasets are used. Results should not be assumed to represent real-world Swiggy customer behaviour.

### Limitations

- Synthetic data may not capture real-world patterns.
- Refund cases are imbalanced.
- Performance depends on the selected classification threshold.
- Multiple complaints in one ticket can cause classification ambiguity.
- Retrieval quality depends on policy chunking and embedding similarity.

### Human oversight

A high refund-risk prediction is a prioritisation signal only. It must not be the sole reason to reject a refund.

## Monitoring and retraining

For production deployment, monitor:

- Feature distribution changes and data drift.
- Missing and invalid input rates.
- Refund recall, precision and average precision.
- Model performance across customer and city groups.
- Ticket classification macro-F1 and per-class recall.
- Policy retrieval Hit@1 and Hit@3.
- Out-of-scope refusal behaviour.
- API errors and response latency.

Investigate material changes in model performance, data quality or subgroup metrics.

Retraining should use updated labelled data and require validation before deployment. Continuous production monitoring and automated retraining are not implemented in this project.

## Versioning

Git is used for source-code and documentation versioning.

The refund-risk model registry records Model v1 and Model v2. Model artifacts and generated data are stored separately from source code.

DVC and a dedicated production model registry service are not implemented.

## Responsible AI checklist

- [x] Synthetic data used for the assignment.
- [x] Missing values and duplicate records audited.
- [x] Model evaluation includes precision, recall, F1 and ROC-AUC.
- [x] Refund-risk threshold and business-cost trade-offs evaluated.
- [x] City-tier subgroup evaluation performed.
- [x] Model limitations documented.
- [x] Human review recommended for high-risk predictions.
- [x] Out-of-scope policy questions tested.
- [ ] Continuous production monitoring implemented.
- [ ] Production retraining pipeline implemented.
