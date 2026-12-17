import json
import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
from main import app


def probar_api_estres() -> None:
    with TestClient(app) as client:
        print("=" * 70)
        print(" 1. GET / Y GET /salud")
        print("=" * 70)
        r_root = client.get("/")
        r_health = client.get("/salud")
        print(f"GET /      -> {r_root.status_code} {json.dumps(r_root.json(), ensure_ascii=False)}")
        print(f"GET /salud -> {r_health.status_code} {json.dumps(r_health.json(), ensure_ascii=False)}")
        assert r_root.status_code == 200
        assert r_health.status_code == 200 and r_health.json()["modelo_cargado"] is True

        print("\n" + "=" * 70)
        print(" 2. POST /predecir - CASO BAJO ESTRÉS")
        print("=" * 70)
        payload_bajo = {
            "horas_sueno": 8.2,
            "horas_trabajo": 6.5,
            "actividad_fisica": 1.8,
            "nivel_cansancio": 3.0,
        }
        r_bajo = client.post("/predecir", json=payload_bajo)
        print(f"Status: {r_bajo.status_code}")
        print(json.dumps(r_bajo.json(), indent=2, ensure_ascii=False))
        assert r_bajo.status_code == 200
        assert r_bajo.json()["nivel_estres"] == "bajo"

        print("\n" + "=" * 70)
        print(" 3. POST /predecir - CASO ESTRÉS MODERADO")
        print("=" * 70)
        payload_medio = {
            "horas_sueno": 4.8,
            "horas_trabajo": 10.5,
            "actividad_fisica": 0.2,
            "nivel_cansancio": 7.4,
        }
        r_medio = client.post("/predecir", json=payload_medio)
        print(f"Status: {r_medio.status_code}")
        print(json.dumps(r_medio.json(), indent=2, ensure_ascii=False))
        assert r_medio.status_code == 200
        assert r_medio.json()["nivel_estres"] == "medio"

        print("\n" + "=" * 70)
        print(" 4. POST /predecir - VALIDACIÓN PYDANTIC (DATO INVÁLIDO -> 422)")
        print("=" * 70)
        payload_invalido = {
            "horas_sueno": 30.0,
            "horas_trabajo": -2.0,
            "actividad_fisica": 1.0,
            "nivel_cansancio": 15.0,
        }
        r_err = client.post("/predecir", json=payload_invalido)
        print(f"Status esperado 422 -> recibido: {r_err.status_code}")
        print(f"Errores detectados por Pydantic: {len(r_err.json()['detail'])}")
        assert r_err.status_code == 422


if __name__ == "__main__":
    probar_api_estres()
