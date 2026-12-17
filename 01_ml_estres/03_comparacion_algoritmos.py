import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def comparar_algoritmos() -> None:
    dataset_path = os.path.join(os.path.dirname(__file__), "data", "dataset_estres.csv")
    df = pd.read_csv(dataset_path)

    X = df.drop(columns=["nivel_estres"])
    y = df["nivel_estres"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    modelos = {
        "Logistic Regression": Pipeline([
            ("escalador", StandardScaler()),
            ("clasificador", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
    }

    resultados = []
    resumen_metricas = {}
    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)

        y_pred_train = modelo.predict(X_train)
        y_pred_test = modelo.predict(X_test)

        acc_train = accuracy_score(y_train, y_pred_train)
        acc_test = accuracy_score(y_test, y_pred_test)
        prec_w = precision_score(y_test, y_pred_test, average="weighted", zero_division=0)
        rec_w = recall_score(y_test, y_pred_test, average="weighted", zero_division=0)
        f1_w = f1_score(y_test, y_pred_test, average="weighted", zero_division=0)
        f1_m = f1_score(y_test, y_pred_test, average="macro", zero_division=0)

        resumen_metricas[nombre] = {
            "acc_train": acc_train * 100,
            "acc_test": acc_test * 100,
            "f1_w": f1_w * 100,
            "f1_m": f1_m * 100,
        }

        resultados.append({
            "Algoritmo": nombre,
            "Accuracy Train": f"{acc_train * 100:.2f}%",
            "Accuracy Test": f"{acc_test * 100:.2f}%",
            "Precision (W)": f"{prec_w * 100:.2f}%",
            "Recall (W)": f"{rec_w * 100:.2f}%",
            "F1-Score (W)": f"{f1_w * 100:.2f}%",
            "F1-Score (Macro)": f"{f1_m * 100:.2f}%",
        })

    tabla = pd.DataFrame(resultados)

    print("=" * 88)
    print(" COMPARACIÓN DE ALGORITMOS CON LAS MISMAS PARTICIONES (TRAIN=240 / TEST=60)")
    print("=" * 88)
    print(tabla.to_string(index=False))

    lr = resumen_metricas["Logistic Regression"]
    dt = resumen_metricas["Decision Tree"]
    rf = resumen_metricas["Random Forest"]

    print("\n" + "=" * 88)
    print(" ANÁLISIS DE RESULTADOS")
    print("=" * 88)
    print(
        f"1. Mejor desempeño: Logistic Regression obtuvo el mejor rendimiento en el conjunto de\n"
        f"   prueba ({lr['acc_test']:.2f}% de Accuracy y {lr['f1_w']:.2f}% de F1 ponderado), superando\n"
        f"   a Random Forest ({rf['acc_test']:.2f}%) y a Decision Tree ({dt['acc_test']:.2f}%).\n"
        f"2. Por qué gana Logistic Regression: En este dataset de estrés, las variables guardan\n"
        f"   una relación bastante lineal y progresiva (menos sueño y mayor cansancio aumentan el\n"
        f"   estrés), por lo que una frontera lineal generaliza mejor con 240 datos de entrenamiento\n"
        f"   (Train {lr['acc_train']:.2f}% vs Test {lr['acc_test']:.2f}%, sin sobreajuste).\n"
        f"3. Por qué Random Forest supera a Decision Tree: Un solo árbol ({dt['acc_test']:.2f}% en Test\n"
        f"   frente a {dt['acc_train']:.2f}% en Train) se sobreajusta a cortes particulares del entrenamiento.\n"
        f"   Random Forest promedia 100 árboles y reduce esa varianza, logrando {rf['acc_test']:.2f}% en Test.\n"
        f"4. Nota sobre la clase 'alto': El dataset completo solo contiene 3 registros 'alto'\n"
        f"   (2 en entrenamiento y 1 en prueba), por lo que ningún modelo logra aprender bien esa\n"
        f"   clase minoritaria hasta contar con más ejemplos reales."
    )


if __name__ == "__main__":
    comparar_algoritmos()
