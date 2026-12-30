# Telco Churn Prediction System

FastAPI service serving Logistic Regression (artifacts/logreg_churn_model.joblib, ROC-AUC 0.8351, recall 0.7968, 0.01 MB) with a browser GUI (/ui) and SQLite logging.
## Run
uvicorn src.churn_system.api.main:app --reload
- GUI: http://127.0.0.1:8000/ui
- Docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
