
from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]


def load_params():
    with open(ROOT / "params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def split_data():
    params = load_params()
    split_params = params["split"]

    test_size = split_params["test_size"]
    n_bins = split_params["n_bins"]
    seed = split_params["seed"]

    input_path = ROOT / "data" / "processed" / "dataset.csv"
    output_dir = ROOT / "data" / "split"

    df = pd.read_csv(input_path)

    X = df.drop(columns=["SalePrice"])
    y = df["SalePrice"]

    y_bins = pd.qcut(y, q=n_bins, labels=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y_bins
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(output_dir / "X_train.csv", index=False)
    X_test.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_frame().to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_frame().to_csv(output_dir / "y_test.csv", index=False)

    print("===== SÉPARATION DES DONNÉES =====")
    print("Train :", X_train.shape)
    print("Test :", X_test.shape)
    print("Test size :", test_size)
    print("Nombre de classes :", n_bins)
    print("Seed :", seed)
    print("Fichiers enregistrés dans :", output_dir)


if __name__ == "__main__":
    split_data()
