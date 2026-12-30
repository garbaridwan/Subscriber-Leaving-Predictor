from pathlib import Path

code = '''from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "logreg_churn_model.joblib"
DB_PATH = PROJECT_ROOT / "artifacts" / "predictions.db"


class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    model_name: str


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                churn_probability REAL NOT NULL,
                churn_prediction INTEGER NOT NULL,
                contract TEXT NOT NULL,
                tenure INTEGER NOT NULL,
                monthly_charges REAL NOT NULL
            )
            """
        )
        conn.commit()


def log_prediction(
    db_path: Path,
    model_name: str,
    probability: float,
    prediction: int,
    payload: CustomerFeatures,
) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                created_at, model_name, churn_probability, churn_prediction,
                contract, tenure, monthly_charges
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                model_name,
                probability,
                prediction,
                payload.Contract,
                payload.tenure,
                payload.MonthlyCharges,
            ),
        )
        conn.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found at: {MODEL_PATH}")
    init_db(DB_PATH)
    app.state.model = joblib.load(MODEL_PATH)
    app.state.model_name = MODEL_PATH.name
    yield


app = FastAPI(
    title="Telco Churn Prediction API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
        "model_name": getattr(app.state, "model_name", None),
    }


@app.get("/ui", response_class=HTMLResponse)
def ui() -> str:
    return """<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>Churn Prediction GUI</title>
    <style>
      body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; }
      .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; }
      label { display: flex; flex-direction: column; font-size: 0.9rem; gap: 0.25rem; }
      button { margin-top: 1rem; padding: 0.65rem 1.2rem; font-size: 1rem; cursor: pointer; }
      #result { margin-top: 1rem; padding: 1rem; background: #f4f6f8; border-radius: 8px; }
    </style>
  </head>
  <body>
    <h1>Telco Churn Predictor</h1>
    <form id="churn-form" class="grid">
      <label>gender <select name="gender"><option>Female</option><option>Male</option></select></label>
      <label>SeniorCitizen <input type="number" name="SeniorCitizen" value="0" min="0" max="1" /></label>
      <label>Partner <select name="Partner"><option>Yes</option><option>No</option></select></label>
      <label>Dependents <select name="Dependents"><option>No</option><option>Yes</option></select></label>
      <label>tenure <input type="number" name="tenure" value="2" min="0" /></label>
      <label>PhoneService <select name="PhoneService"><option>Yes</option><option>No</option></select></label>
      <label>MultipleLines <select name="MultipleLines"><option>No</option><option>Yes</option><option>No phone service</option></select></label>
      <label>InternetService <select name="InternetService"><option>Fiber optic</option><option>DSL</option><option>No</option></select></label>
      <label>OnlineSecurity <select name="OnlineSecurity"><option>No</option><option>Yes</option><option>No internet service</option></select></label>
      <label>OnlineBackup <select name="OnlineBackup"><option>No</option><option>Yes</option><option>No internet service</option></select></label>
      <label>DeviceProtection <select name="DeviceProtection"><option>No</option><option>Yes</option><option>No internet service</option></select></label>
      <label>TechSupport <select name="TechSupport"><option>No</option><option>Yes</option><option>No internet service</option></select></label>
      <label>StreamingTV <select name="StreamingTV"><option>No</option><option>Yes</option><option>No internet service</option></select></label>
      <label>StreamingMovies <select name="StreamingMovies"><option>No</option><option>Yes</option><option>No internet service</option></select></label>
      <label>Contract <select name="Contract"><option>Month-to-month</option><option>One year</option><option>Two year</option></select></label>
      <label>PaperlessBilling <select name="PaperlessBilling"><option>Yes</option><option>No</option></select></label>
      <label>PaymentMethod <select name="PaymentMethod"><option>Electronic check</option><option>Mailed check</option><option>Bank transfer (automatic)</option><option>Credit card (automatic)</option></select></label>
      <label>MonthlyCharges <input type="number" step="0.01" name="MonthlyCharges" value="79.85" /></label>
      <label>TotalCharges <input type="number" step="0.01" name="TotalCharges" value="159.7" /></label>
      <div style="grid-column: 1 / -1;"><button type="submit">Predict Churn</button></div>
    </form>
    <pre id="result">Submit a customer profile to see risk.</pre>
    <script>
      const intFields = new Set(["SeniorCitizen", "tenure"]);
      const floatFields = new Set(["MonthlyCharges", "TotalCharges"]);
      document.getElementById("churn-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        const data = Object.fromEntries(new FormData(e.target).entries());
        for (const k of Object.keys(data)) {
          if (intFields.has(k)) data[k] = parseInt(data[k], 10);
          if (floatFields.has(k)) data[k] = parseFloat(data[k]);
        }
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        });
        document.getElementById("result").textContent = JSON.stringify(await res.json(), null, 2);
      });
    </script>
  </body>
</html>"""


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures) -> PredictionResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    row_df = pd.DataFrame([features.model_dump()])
    probability = float(model.predict_proba(row_df)[0, 1])
    prediction = int(probability >= 0.5)

    log_prediction(
        db_path=DB_PATH,
        model_name=app.state.model_name,
        probability=probability,
        prediction=prediction,
        payload=features,
    )

    return PredictionResponse(
        churn_probability=round(probability, 4),
        churn_prediction=prediction,
        model_name=app.state.model_name,
    )
'''

target = Path("src/churn_system/api/main.py")
target.write_text(code, encoding="utf-8")
print(f"Updated {target}")