# Subscriber Leaving Predictor

End-to-end FastAPI service for predicting customer leaving using a scikit-learn Logistic Regression pipeline (artifacts/logreg_churn_model.joblib). Includes a browser GUI (/ui), interactive OpenAPI docs (/docs), health checks (/health), and SQLite prediction logging.
## Model Highlights
- Selected model: Logistic Regression pipeline (0.01 MB)
- Validation ROC-AUC: 0.8351 | Churn recall: 0.7968
## Endpoints
- GET /health - verifies API status and model loading
- GET /ui - interactive browser form for predictions
- POST /predict - runs inference and logs results to SQLite
- GET /docs - Swagger UI schema explorer
## Run Locally
1. Create and activate a virtual environment, then install dependencies: pip install -r requirements.txt
2. Start the server: uvicorn src.churn_system.api.main:app --reload
3. Open http://127.0.0.1:8000/ui
## Deployment Notes
GitHub hosts the source code; a cloud host like Render is required to run the server publicly. On ephemeral container disks, artifacts/predictions.db resets on restarts or redeploys unless you attach a persistent disk or switch to Postgres.
