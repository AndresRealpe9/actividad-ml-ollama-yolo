import importlib.util
import json
import os
from fastapi.testclient import TestClient


def cargar_modulo(nombre: str, ruta_relativa: str):
    ruta = os.path.join(os.path.dirname(__file__), ruta_relativa)
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def probar() -> None:
    mod_general = cargar_modulo("ollama_general_main", os.path.join("api_ollama_general", "main.py"))
    mod_python = cargar_modulo("ollama_python_main", os.path.join("reto_asistente_programacion", "main.py"))

    print("=" * 75)
    print(" 1. ASISTENTE GENERAL (OLLAMA + LLAMA 3.2)")
    print("=" * 75)
    with TestClient(mod_general.app) as c1:
        r1 = c1.post(
            "/preguntar",
            json={"pregunta": "¿Cuál es la diferencia entre lista y tupla en Python?", "temperatura": 0.4},
        )
        print("Status:", r1.status_code)
        print(json.dumps(r1.json(), indent=2, ensure_ascii=False))
        assert r1.status_code == 200

    print("\n" + "=" * 75)
    print(" 2. ASISTENTE ESPECIALIZADO EN PYTHON")
    print("=" * 75)
    with TestClient(mod_python.app) as c2:
        r2 = c2.post(
            "/orientar",
            json={
                "pregunta": "¿Para qué sirve train_test_split en scikit-learn?",
                "tema": "Machine Learning",
                "temperatura": 0.3,
            },
        )
        print("Status:", r2.status_code)
        print(json.dumps(r2.json(), indent=2, ensure_ascii=False))
        assert r2.status_code == 200


if __name__ == "__main__":
    probar()
