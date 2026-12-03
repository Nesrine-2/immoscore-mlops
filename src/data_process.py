
from pathlib import Path
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_params():
    with open(ROOT / "params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def process_data():
    params = load_params()
    threshold = params["process"]["corr_threshold"]

    input_path = ROOT / "data" / "raw" / "data.csv"
    output_path = ROOT / "data" / "processed" / "dataset.csv"

    df = pd.read_csv(input_path)

    # Garder uniquement les variables numériques
    df_num = df.select_dtypes(include=["number"])

    # Supprimer l'identifiant
    df_num = df_num.drop(columns=["Id"], errors="ignore")

    # Supprimer les lignes incomplètes
    df_num = df_num.dropna()

    if "SalePrice" not in df_num.columns:
        raise ValueError("La colonne SalePrice est absente du dataset.")

    # Sélectionner les variables selon leur corrélation avec SalePrice
    correlations = df_num.corr()["SalePrice"].abs()
    selected_features = correlations[
        (correlations >= threshold) & (correlations.index != "SalePrice")
    ].index.tolist()

    # Conserver obligatoirement la cible
    selected_columns = selected_features + ["SalePrice"]
    df_processed = df_num[selected_columns]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_processed.to_csv(output_path, index=False)

    print("===== PRÉPARATION DES DONNÉES =====")
    print("Dimensions :", df_processed.shape)
    print("Variables retenues :", selected_features)
    print("Seuil de corrélation :", threshold)
    print("Fichier créé :", output_path)


if __name__ == "__main__":
    process_data()
