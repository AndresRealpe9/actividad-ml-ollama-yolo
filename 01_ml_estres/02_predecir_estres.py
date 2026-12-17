import os
import pickle
import pandas as pd


def cargar_modelo():
    modelo_path = os.path.join(os.path.dirname(__file__), "modelos", "modelo_estres.pkl")
    if not os.path.exists(modelo_path):
        raise FileNotFoundError(
            f"No se encontró el modelo en {modelo_path}. Ejecute primero 01_entrenamiento_estres.py"
        )

    with open(modelo_path, "rb") as f:
        modelo = pickle.load(f)

    print(f"Modelo cargado exitosamente desde: {modelo_path}")
    return modelo


def predecir_nuevos_casos() -> None:
    modelo = cargar_modelo()

    nuevos_casos = pd.DataFrame([
        {
            "descripcion": "Persona A (Buen descanso y actividad física)",
            "horas_sueno": 8.2,
            "horas_trabajo": 6.5,
            "actividad_fisica": 1.8,
            "nivel_cansancio": 3.0,
        },
        {
            "descripcion": "Persona B (Poco sueño y cansancio elevado)",
            "horas_sueno": 4.8,
            "horas_trabajo": 10.5,
            "actividad_fisica": 0.2,
            "nivel_cansancio": 7.4,
        },
        {
            "descripcion": "Persona C (Sobrecarga extrema y casi sin descanso)",
            "horas_sueno": 3.8,
            "horas_trabajo": 11.5,
            "actividad_fisica": 0.0,
            "nivel_cansancio": 8.6,
        },
    ])

    columnas_predictoras = [
        "horas_sueno",
        "horas_trabajo",
        "actividad_fisica",
        "nivel_cansancio",
    ]
    X_nuevos = nuevos_casos[columnas_predictoras]

    predicciones = modelo.predict(X_nuevos)
    probabilidades = modelo.predict_proba(X_nuevos)
    clases = list(modelo.classes_)

    print("\n" + "=" * 70)
    print(" PREDICCIÓN CON NUEVOS DATOS")
    print("=" * 70)

    for i, fila in nuevos_casos.iterrows():
        probs_texto = " | ".join(
            f"{clase}: {prob * 100:.1f}%" for clase, prob in zip(clases, probabilidades[i])
        )
        print(f"\nCaso: {fila['descripcion']}")
        print(
            f" - Entradas: sueño={fila['horas_sueno']}h, trabajo={fila['horas_trabajo']}h, "
            f"actividad={fila['actividad_fisica']}h, cansancio={fila['nivel_cansancio']}"
        )
        print(f" => Nivel de estrés predicho: {predicciones[i].upper()}")
        print(f" => Probabilidades: [{probs_texto}]")


if __name__ == "__main__":
    predecir_nuevos_casos()
