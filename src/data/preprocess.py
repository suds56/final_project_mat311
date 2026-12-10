import os
import pandas as pd
from .load_data import load_dataset


def clean_dataset(data):
    data = data.copy()
    support = data["Support Calls"].replace("none", "0")
    data["Support Calls"] = pd.to_numeric(support)

    due = pd.to_datetime("2024-" + data["Last Due Date"], format="%Y-%m-%d")
    paid = pd.to_datetime("2024-" + data["Last Payment Date"], format="%Y-%m-%d")
    delay = (paid - due).dt.days
    present = data["Payment Delay"].notna()
    assert (delay[present] == data.loc[present, "Payment Delay"]).all()
    data["Payment Delay"] = delay

    return data


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    for name in ("train", "test"):
        raw = load_dataset(f"data/raw/{name}.csv")
        cleaned = clean_dataset(raw)
        processed_path = f"data/processed/{name}.csv"
        cleaned.to_csv(processed_path, index=False)
        print(f"Cleaned data saved to {processed_path}")
