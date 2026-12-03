
from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]


def evaluate_model():
    split_dir = ROOT / "data" / "split"
    model_path = ROOT / "models" / "model.pkl"
    reports_dir = ROOT / "reports"

    model = joblib.load(model_path)

    X_train = pd.read_csv(split_dir / "X_train.csv")
    X_test = pd.read_csv(split_dir / "X_test.csv")
    y_train = pd.read_csv(split_dir / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(split_dir / "y_test.csv").squeeze("columns")

    results = {}

    for name, X, y in [
        ("train", X_train, y_train),
        ("test", X_test, y_test)
    ]:
        predictions = model.predict(X)

        rmse = mean_squared_error(y, predictions) ** 0.5
        r2 = r2_score(y, predictions)

        results[name] = {
            "RMSE": float(rmse),
            "R2": float(r2)
        }

    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path = reports_dir / "metrics.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("===== ÉVALUATION DU MODÈLE =====")

    for dataset, metrics in results.items():
        print(f"\n{dataset.upper()}")
        print(f"RMSE : {metrics['RMSE']:.2f}")
        print(f"R2   : {metrics['R2']:.4f}")

    print("\nRésultats enregistrés :", output_path)


if __name__ == "__main__":
    evaluate_model()


