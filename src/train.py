
from pathlib import Path
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parents[1]


def train_model():
    split_dir = ROOT / "data" / "split"
    model_dir = ROOT / "models"

    X_train = pd.read_csv(split_dir / "X_train.csv")
    y_train = pd.read_csv(split_dir / "y_train.csv").squeeze("columns")

    model = LinearRegression()
    model.fit(X_train, y_train)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"

    joblib.dump(model, model_path)

    print("===== ENTRAÎNEMENT =====")
    print("Modèle :", type(model).__name__)
    print("Nombre d'observations :", len(X_train))
    print("Modèle sauvegardé :", model_path)


if __name__ == "__main__":
    train_model()
