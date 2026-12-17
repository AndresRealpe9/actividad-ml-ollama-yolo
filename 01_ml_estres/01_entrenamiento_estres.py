import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main() -> None:
    print("=" * 70)
    print(" PASO 1: CARGA DEL DATASET REAL DE ESTRÉS CON PANDAS")
    print("=" * 70)
    dataset_path = os.path.join(os.path.dirname(__file__), "data", "dataset_estres.csv")
    df = pd.read_csv(dataset_path)

    print(f"Dataset cargado desde: {dataset_path}")
    print(f"Dimensiones: {df.shape[0]} filas, {df.shape[1]} columnas\n")
    print("Primeras 5 filas:")
    print(df.head())
    print("\nValores nulos por columna:")
    print(df.isnull().sum())

    print("\n" + "=" * 70)
    print(" PASO 2: VARIABLES PREDICTORAS (X) Y VARIABLE OBJETIVO (y)")
    print("=" * 70)
    X = df.drop(columns=["nivel_estres"])
    y = df["nivel_estres"]

    print(f"Variables predictoras (X): {list(X.columns)}")
    print("Variable objetivo (y): 'nivel_estres'")
    print("Distribución de clases:")
    print(y.value_counts())

    print("\n" + "=" * 70)
    print(" PASO 3: DIVISIÓN EN ENTRENAMIENTO Y PRUEBA (SIN FUGA DE DATOS)")
    print("=" * 70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Entrenamiento (Train): {X_train.shape[0]} registros")
    print(f"Prueba (Test):         {X_test.shape[0]} registros")
    print("Distribución en Train:", y_train.value_counts().to_dict())
    print("Distribución en Test: ", y_test.value_counts().to_dict())

    print("\n" + "=" * 70)
    print(" PASO 4: ENTRENAMIENTO CON PIPELINE (SCALER + REGRESIÓN LOGÍSTICA)")
    print("=" * 70)
    clasificador = LogisticRegression(max_iter=1000, random_state=42)
    modelo = Pipeline([
        ("escalador", StandardScaler()),
        ("clasificador", clasificador),
    ])

    modelo.fit(X_train, y_train)
    print("Modelo entrenado correctamente con modelo.fit(X_train, y_train).")
    print(f"Clases aprendidas: {list(modelo.classes_)}")

    print("\n" + "=" * 70)
    print(" PASO 5: EVALUACIÓN EN DATOS NO VISTOS (CONJUNTO DE PRUEBA)")
    print("=" * 70)
    y_pred = modelo.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Exactitud (Accuracy): {acc * 100:.2f}%\n")

    etiquetas = ["bajo", "medio", "alto"]
    print("Matriz de confusión (filas=real, columnas=predicción [bajo, medio, alto]):")
    print(confusion_matrix(y_test, y_pred, labels=etiquetas))

    print("\nReporte de clasificación (classification_report):")
    print(classification_report(y_test, y_pred, labels=etiquetas, zero_division=0))

    print("=" * 70)
    print(" PASO 6: GUARDADO DEL MODELO ENTRENADO CON PICKLE")
    print("=" * 70)
    output_dir = os.path.join(os.path.dirname(__file__), "modelos")
    os.makedirs(output_dir, exist_ok=True)
    modelo_path = os.path.join(output_dir, "modelo_estres.pkl")

    with open(modelo_path, "wb") as f:
        pickle.dump(modelo, f)

    print(f"Modelo guardado exitosamente en: {modelo_path}")


if __name__ == "__main__":
    main()
