# Career Recommendation Engine (FastAPI + scikit-learn)

A production-ready starter you can **train** and **serve**.

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

# Train (auto-detects uploaded CSV if present at /mnt/data/synthetic_user_profiles_large (1).csv)
python src/train.py

# Serve API
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Data Expectations

- `skills` (comma-separated; e.g., "python,sql,ml")
- `interests` (comma-separated; e.g., "data,ai,visualization")
- `education_level` (text)
- `years_experience` (number)
- `labels` (comma-separated target careers)

If missing, trainer generates a tiny dummy dataset.

## API

`GET /healthz`, `GET /metadata`, `GET /labels`, `POST /predict`

Example:

```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{
  "skills": ["python","sql","pandas"],
  "interests": ["data","ai"],
  "education_level": "bachelor",
  "years_experience": 1.0
}'
```
