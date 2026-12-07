from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from train import DATA_PATH, OUTPUT_DIR, TARGET_COLUMN, load_data


def run_eda() -> pd.DataFrame:
    raw_data = pd.read_csv(DATA_PATH)
    data = load_data()
    print("First five records:\n", raw_data.head().to_string(index=False))
    print(f"\nShape: {raw_data.shape}")
    print("\nData types:\n", raw_data.dtypes.to_string())
    print("\nSummary statistics:\n", raw_data.describe(include="all").to_string())
    print("\nMissing values:\n", raw_data.isna().sum().to_string())
    print("\nDuplicate records:", raw_data.duplicated().sum())
    print("\nUnique categorical values:")
    for column in raw_data.select_dtypes(include=["str", "object", "category"]).columns:
        print(f"  {column}: {sorted(raw_data[column].dropna().unique().tolist())}")
    print(
        "\nTarget class distribution:\n",
        raw_data[TARGET_COLUMN].value_counts(dropna=False).to_string(),
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    sns.countplot(data=data, x=TARGET_COLUMN, order=data[TARGET_COLUMN].value_counts().index)
    plt.title("Traffic congestion level distribution")
    plt.xlabel("Congestion level")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "congestion_distribution.png", dpi=150)
    plt.close()

    sns.boxplot(data=data, x=TARGET_COLUMN, y="vehicle_count")
    plt.title("Vehicle count by congestion level")
    plt.xlabel("Congestion level")
    plt.ylabel("Vehicle count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "traffic_relationship.png", dpi=150)
    plt.close()
    print(f"\nPlots saved in {OUTPUT_DIR}")
    return data


if __name__ == "__main__":
    run_eda()
