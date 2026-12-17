import json
import os
import sys
from unittest.mock import patch
import requests
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
import main as integrador


def ejecutar_suite() -> None:
    with TestClient(integrador.app) as client:
        print("=" * 80)
        print(" 1. GET / Y GET /salud")
        print("=" * 80)
        r_root = client.get("/")
        r_salud = client.get("/salud")
        print("GET /     ->", r_root.status_code, json.dumps(r_root.json(), ensure_ascii=False))
        print("GET /salud->", r_salud.status_code, json.dumps(r_salud.json(), ensure_ascii=False))
        assert r_root.status_code == 200
        assert r_salud.status_code == 200 and r_salud.json()["modelo_disponible"] is True

        print("\n" + "=" * 80)
        print(" 2. VALIDACIONES DE ERRORES (422, 503, 504)")
        print("=" * 80)
        r_422 = client.post("/asistente/preguntar", json={"pregunta": "   "})
        with patch.object(integrador.requests, "post", side_effect=requests.exceptions.ConnectionError("off")):
            r_503 = client.post("/asistente/preguntar", json={"pregunta": "¿Qué es una función?"})
        with patch.object(integrador.requests, "post", side_effect=requests.exceptions.Timeout("timeout")):
            r_504 = client.post("/asistente/preguntar", json={"pregunta": "¿Qué es una función?"})
        print(f"Vacía -> {r_422.status_code} | Ollama apagado -> {r_503.status_code} | Timeout -> {r_504.status_code}")
        assert r_422.status_code == 422 and r_503.status_code == 503 and r_504.status_code == 504

        print("\n" + "=" * 80)
        print(" 3. CONSULTA REAL CON SESIÓN (MODO ejemplo_codigo)")
        print("=" * 80)
        r_1 = client.post(
            "/asistente/preguntar",
            json={
                "pregunta": "¿Cómo recorrer una lista con índice usando enumerate en Python?",
                "lenguaje": "Python",
                "modo": "ejemplo_codigo",
                "session_id": "edwin-test",
                "temperatura": 0.3,
            },
        )
        print("Status:", r_1.status_code)
        print(json.dumps(r_1.json(), indent=2, ensure_ascii=False))
        assert r_1.status_code == 200 and r_1.json()["mensajes_en_sesion"] == 2

        print("\n" + "=" * 80)
        print(" 4. CONSULTA REAL DE SEGUIMIENTO EN LA MISMA SESIÓN (MODO explicar)")
        print("=" * 80)
        r_2 = client.post(
            "/asistente/preguntar",
            json={
                "pregunta": "Y en ese ejemplo, ¿para qué sirve el parámetro start=1?",
                "lenguaje": "Python",
                "modo": "explicar",
                "session_id": "edwin-test",
                "temperatura": 0.3,
            },
        )
        print("Status:", r_2.status_code)
        print(json.dumps(r_2.json(), indent=2, ensure_ascii=False))
        assert r_2.status_code == 200 and r_2.json()["mensajes_en_sesion"] == 4

        print("\n" + "=" * 80)
        print(" 5. CONSULTA Y LIMPIEZA DE HISTORIAL")
        print("=" * 80)
        r_hist = client.get("/asistente/historial/edwin-test")
        r_del = client.delete("/asistente/historial/edwin-test")
        print("Historial:", r_hist.status_code, "total_mensajes=", r_hist.json()["total_mensajes"])
        print("Limpieza:", r_del.status_code, r_del.json())
        assert r_hist.status_code == 200 and r_hist.json()["total_mensajes"] == 4
        assert r_del.status_code == 200 and r_del.json()["limpiado"] is True


if __name__ == "__main__":
    ejecutar_suite()
