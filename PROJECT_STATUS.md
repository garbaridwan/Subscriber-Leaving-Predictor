# Project 1 Status: Customer Churn Prediction System

- **Current Stage:** Task 1 (Environment & Status Setup)
- **Database Choice:** Local SQLite for Day 1 (`DATABASE_URL` configurable for PostgreSQL later)
- **Python Environment:** Python 3.14.7 inside `.venv`
- **Dataset:** Telco Customer Churn CSV placed under `Data\raw\`
- **Completed:**
  - Created `CUSTOMER_CHUNK_PROJECT1` and `Data\raw\`
  - Created and activated `.venv`
- **Pending:**
  - Verify CSV filename inside `Data\raw\`
  - Create folders for `src`, `tests`, `notebooks`, and `configs`
  - Install packages and run first data check
- **Notes / Risks:** Python 3.14.7 is very new; watch for wheel issues when installing ML packages.
# Project Status — Day 1: Customer Churn Prediction System

- **Current Stage:** Baseline model trained & saved
- **Dataset:** Telco Customer Churn (7,043 raw rows -> 7,032 cleaned rows; 11 missing `TotalCharges` dropped)
- **Completed:**
  - `src\churn_system\data\validate.py`
  - `src\churn_system\data\clean.py`
  - `src\churn_system\models\train_baseline.py` (Random Forest, 0.761 test accuracy)
  - `artifacts\baseline_churn_model.joblib` (54.17 MB)
- **Next:** Compare Logistic Regression baseline (or build FastAPI `/predict` endpoint)
Active model: artifacts\logreg_churn_model.joblib (ROC-AUC 0.8351, churn recall 0.7968, 0.01 MB—beating the 54.17 MB Random Forest baseline).

Serving & logging: src\churn_system\api\main.py (/health, /predict, SQLite logging in artifacts\predictions.db).