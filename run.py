from pathlib import Path
import json

from src.data_loading import load_boston_dataframe
from src.train import train_project


def main() -> None:
    df = load_boston_dataframe(Path("data/boston_housing.csv"))

    artifacts = train_project(
        df=df,
        model_output=Path("models/best_random_forest.joblib"),
        figure_output=Path("reports/figures/top_5_feature_importance.png"),
        random_state=42,
    )

    metrics_path = Path("reports/metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(artifacts.metrics, indent=2), encoding="utf-8")

    print("Training complete.")
    for key, value in artifacts.metrics.items():
        print(f"{key}: {value}")

    print("\nTop 5 important features:")
    for feat, score in artifacts.top_features.items():
        print(f"{feat}: {score:.4f}")


if __name__ == "__main__":
    main()
