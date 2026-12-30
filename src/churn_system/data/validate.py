from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "customerID",
    "tenure",
    "Contract",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}


def validate_churn_csv(csv_path: str | Path) -> dict[str, object]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    total_charges_numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
    bad_total_charges = int(total_charges_numeric.isna().sum())

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "unique_customer_ids": int(df["customerID"].nunique()),
        "bad_total_charges_count": bad_total_charges,
        "churn_counts": df["Churn"].value_counts(dropna=False).to_dict(),
    }


if __name__ == "__main__":
    summary = validate_churn_csv("Data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    for key, value in summary.items():
        print(f"{key}: {value}")