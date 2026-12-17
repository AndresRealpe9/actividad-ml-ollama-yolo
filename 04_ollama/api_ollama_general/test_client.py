import json
import os
import sys
from unittest.mock import patch
import requests
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
import main as api_general


def probar() -> None:
    with TestClient(api_general.app) as client:
        print("=" * 75)
        print(" 1. GET /")
        print("=" * 75)
        r_root = client.get("/")
        print(r_root.status_code, json.dumps(r_root.json(), ensure_ascii=False))
        assert r_root.status_code == 200

        print("\n" + "=" * 75)
        print(" 2. VALIDACIÓN PREGUNTA VACÍA Y SOLO ESPACIOS (ESPERADO 422)")
        print("=" * 75)
        r_vacia = client.post("/preguntar", json={"pregunta": ""})
        r_espacios = client.post("/preguntar", json={"pregunta": "    "})
        print("Vacía ->", r_vacia.status_code, "| Espacios ->", r_espacios.status_code)
        assert r_vacia.status_code == 422 and r_espacios.status_code == 422

        print("\n" + "=" * 75)
        print(" 3. SIMULACIÓN DE ERRORES: OLLAMA APAGADO (503) Y TIMEOUT (504)")
        print("=" * 75)
        with patch.object(api_general.requests, "post", side_effect=requests.exceptions.ConnectionError("off")):
            r_503 = client.post("/preguntar", json={"pregunta": "¿Qué es Python?"})
        with patch.object(api_general.requests, "post", side_effect=requests.exceptions.Timeout("timeout")):
            r_504 = client.post("/preguntar", json={"pregunta": "¿Qué es Python?"})
        print("Ollama apagado ->", r_503.status_code, r_503.json()["detail"])
        print("Timeout ->", r_504.status_code, r_504.json()["detail"])
        assert r_503.status_code == 503 and r_504.status_code == 504

        print("\n" + "=" * 75)
        print(" 4. CONSULTA REAL EN VIVO CONTRA OLLAMA (LLAMA 3.2)")
        print("=" * 75)
        r_real = client.post(
            "/preguntar",
            json={
                "pregunta": "Explica en 3 líneas qué es Machine Learning y da un ejemplo corto.",
                "temperatura": 0.4,
            },
        )
        print("Status:", r_real.status_code)
        print(json.dumps(r_real.json(), indent=2, ensure_ascii=False))
        assert r_real.status_code == 200


if __name__ == "__main__":
    probar()
