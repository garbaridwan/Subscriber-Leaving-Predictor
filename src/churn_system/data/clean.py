from pathlib import Path
import pandas as pd

from validate import validate_churn_csv


def clean_churn_data(csv_path: str | Path) -> pd.DataFrame:
    validate_churn_csv(csv_path)
    df = pd.read_csv(csv_path)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df["target"] = df["Churn"].map({"No": 0, "Yes": 1})
    if df["target"].isna().any():
        raise ValueError("Unexpected values found in Churn column.")

    df = df.drop(columns=["Churn"])
    return df


if __name__ == "__main__":
    cleaned = clean_churn_data("Data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    print("Cleaned shape:", cleaned.shape)
    print("Target counts:", cleaned["target"].value_counts().to_dict())
    print("Remaining NaNs:", int(cleaned.isna().sum().sum()))