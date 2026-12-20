# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is a synthetic-data customer-support project that combines machine learning, NLP, retrieval-augmented generation (RAG), conversation memory, and FastAPI.

The system supports:
- Refund-risk prediction for orders.
- Customer segmentation using K-Means.
- Support-ticket classification.
- Policy retrieval and grounded answers.
- Tool-based customer-care conversations with memory.
- REST API access for risk prediction, ticket triage, and policy questions.

All project datasets are synthetic. No paid API or cloud service is required.

## Setup

### Requirements

- Python 3.12
- pip
- Git
- The packages listed in `requirements.txt`

### Installation

```bash
git clone https://github.com/megha-kailas/swiggy-care-copilot.git
cd swiggy-care-copilot

python -m venv .venv
