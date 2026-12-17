import json
import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
from main import app


def probar_api_academica() -> None:
    with TestClient(app) as client:
        print("=" * 70)
        print(" 1. GET / (METADATOS Y ORIGEN DEL DATASET)")
        print("=" * 70)
        r_root = client.get("/")
        print(f"Status: {r_root.status_code}")
        print(json.dumps(r_root.json(), indent=2, ensure_ascii=False))
        assert r_root.status_code == 200

        print("\n" + "=" * 70)
        print(" 2. POST /predecir - CASO APROBACIÓN")
        print("=" * 70)
        caso_ok = {
            "age": 17,
            "studytime": 3,
            "failures": 0,
            "freetime": 3,
            "goout": 2,
            "absences": 2,
            "G1": 15,
            "G2": 16,
        }
        r_ok = client.post("/predecir", json=caso_ok)
        print(f"Status: {r_ok.status_code}")
        print(json.dumps(r_ok.json(), indent=2, ensure_ascii=False))
        assert r_ok.status_code == 200 and r_ok.json()["codigo_resultado"] == 1

        print("\n" + "=" * 70)
        print(" 3. POST /predecir - CASO RIESGO DE REPROBACIÓN")
        print("=" * 70)
        caso_riesgo = {
            "age": 18,
            "studytime": 1,
            "failures": 2,
            "freetime": 4,
            "goout": 5,
            "absences": 18,
            "G1": 6,
            "G2": 5,
        }
        r_riesgo = client.post("/predecir", json=caso_riesgo)
        print(f"Status: {r_riesgo.status_code}")
        print(json.dumps(r_riesgo.json(), indent=2, ensure_ascii=False))
        assert r_riesgo.status_code == 200 and r_riesgo.json()["codigo_resultado"] == 0

        print("\n" + "=" * 70)
        print(" 4. POST /predecir - VALIDACIÓN PYDANTIC (422)")
        print("=" * 70)
        r_err = client.post("/predecir", json={"age": 10, "G1": 25})
        print(f"Status esperado 422 -> recibido: {r_err.status_code}")
        assert r_err.status_code == 422


if __name__ == "__main__":
    probar_api_academica()
