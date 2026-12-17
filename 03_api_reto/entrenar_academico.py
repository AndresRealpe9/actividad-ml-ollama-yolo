import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

COLUMNAS_PREDICTORAS = [
    "age",
    "studytime",
    "failures",
    "freetime",
    "goout",
    "absences",
    "G1",
    "G2",
]


def entrenar_modelo() -> None:
    ruta_csv = os.path.join(os.path.dirname(__file__), "data", "student-por.csv")
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(f"No se encontró el dataset real en: {ruta_csv}")

    df = pd.read_csv(ruta_csv, sep=";")
    df["aprobado"] = (df["G3"] >= 10).astype(int)

    X = df[COLUMNAS_PREDICTORAS]
    y = df["aprobado"]

    print("=" * 70)
    print(" ENTRENAMIENTO RETO API: APROBACIÓN ACADÉMICA (DATASET REAL UCI)")
    print("=" * 70)
    print(f"Origen: UCI Machine Learning Repository - student-por.csv ({len(df)} registros)")
    print(f"Variables predictoras (X): {COLUMNAS_PREDICTORAS}")
    print(f"Variable objetivo (y): 'aprobado' -> {y.value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    modelo = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nMuestras -> Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Exactitud en prueba (Accuracy): {acc * 100:.2f}%\n")
    print("Matriz de confusión [Reprobado (0), Aprobado (1)]:")
    print(confusion_matrix(y_test, y_pred))
    print("\nReporte de clasificación:")
    print(classification_report(y_test, y_pred, target_names=["Reprobado (0)", "Aprobado (1)"]))

    dir_modelos = os.path.join(os.path.dirname(__file__), "modelos")
    os.makedirs(dir_modelos, exist_ok=True)
    pkl_path = os.path.join(dir_modelos, "modelo_academico.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(modelo, f)
    print(f"Modelo guardado con Pickle en: {pkl_path}")


if __name__ == "__main__":
    entrenar_modelo()
