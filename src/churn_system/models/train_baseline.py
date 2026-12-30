from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = Path(__file__).resolve().parents[3] / "src" / "churn_system" / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from clean import clean_churn_data


def train_and_evaluate(csv_path: str | Path) -> dict[str, float | str]:
    df = clean_churn_data(csv_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    pipeline.fit(X_train, y_train)

    model_path = Path(__file__).resolve().parents[3] / "artifacts" / "baseline_churn_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Saved model to: {model_path}")

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    roc_auc = float(roc_auc_score(y_test, y_proba))
    print(f"Test ROC-AUC: {roc_auc:.4f}")
    print(classification_report(y_test, y_pred, digits=3))
    return {"roc_auc": roc_auc, "model_path": str(model_path)}


if __name__ == "__main__":
    csv_file = Path(__file__).resolve().parents[3] / "Data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    train_and_evaluate(csv_file)