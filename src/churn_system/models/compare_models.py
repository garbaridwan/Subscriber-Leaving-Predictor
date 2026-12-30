from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parents[3] / "src" / "churn_system" / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from clean import clean_churn_data


def evaluate_models(csv_path: str | Path) -> pd.DataFrame:
    df = clean_churn_data(csv_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    rf_preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )
    rf_pipeline = Pipeline(
        steps=[
            ("preprocess", rf_preprocess),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    lr_preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ]
    )
    lr_pipeline = Pipeline(
        steps=[
            ("preprocess", lr_preprocess),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    artifacts_dir = Path(__file__).resolve().parents[3] / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    candidates = {
        "random_forest": (rf_pipeline, artifacts_dir / "baseline_churn_model.joblib"),
        "logistic_regression": (lr_pipeline, artifacts_dir / "logreg_churn_model.joblib"),
    }

    rows = []
    for name, (pipe, path) in candidates.items():
        pipe.fit(X_train, y_train)
        joblib.dump(pipe, path)

        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)

        roc_auc = float(roc_auc_score(y_test, y_proba))
        recall_1 = float(recall_score(y_test, y_pred, pos_label=1))
        f1_1 = float(f1_score(y_test, y_pred, pos_label=1))
        size_mb = round(path.stat().st_size / (1024 * 1024), 2)

        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, digits=3))

        rows.append(
            {
                "model": name,
                "roc_auc": round(roc_auc, 4),
                "churn_recall": round(recall_1, 4),
                "churn_f1": round(f1_1, 4),
                "size_mb": size_mb,
            }
        )

    summary_df = pd.DataFrame(rows).sort_values(by="roc_auc", ascending=False)
    print("\n=== Comparison Summary ===")
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    csv_file = (
        Path(__file__).resolve().parents[3]
        / "Data"
        / "raw"
        / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )
    evaluate_models(csv_file)