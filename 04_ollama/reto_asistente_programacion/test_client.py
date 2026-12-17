import json
import os
import sys
from unittest.mock import patch
import requests
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
import main as api_python


def probar() -> None:
    with TestClient(api_python.app) as client:
        print("=" * 75)
        print(" 1. GET /")
        print("=" * 75)
        r_root = client.get("/")
        print(r_root.status_code, json.dumps(r_root.json(), ensure_ascii=False))
        assert r_root.status_code == 200

        print("\n" + "=" * 75)
        print(" 2. VALIDACIÓN PREGUNTA VACÍA (422) Y ERRORES (503/504)")
        print("=" * 75)
        r_vacia = client.post("/orientar", json={"pregunta": "   "})
        with patch.object(api_python.requests, "post", side_effect=requests.exceptions.ConnectionError("off")):
            r_503 = client.post("/orientar", json={"pregunta": "¿Qué es una lista en Python?"})
        with patch.object(api_python.requests, "post", side_effect=requests.exceptions.Timeout("timeout")):
            r_504 = client.post("/orientar", json={"pregunta": "¿Qué es una lista en Python?"})
        print("Vacía ->", r_vacia.status_code, "| 503 ->", r_503.status_code, "| 504 ->", r_504.status_code)
        assert r_vacia.status_code == 422 and r_503.status_code == 503 and r_504.status_code == 504

        print("\n" + "=" * 75)
        print(" 3. CONSULTA REAL AL ASISTENTE ESPECIALIZADO EN PYTHON")
        print("=" * 75)
        r_real = client.post(
            "/orientar",
            json={
                "pregunta": "¿Cómo se usa try/except en Python? Dame un ejemplo corto.",
                "tema": "Manejo de excepciones",
                "temperatura": 0.3,
            },
        )
        print("Status:", r_real.status_code)
        print(json.dumps(r_real.json(), indent=2, ensure_ascii=False))
        assert r_real.status_code == 200


if __name__ == "__main__":
    probar()
