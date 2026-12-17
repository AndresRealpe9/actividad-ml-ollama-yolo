import json
import os
import sys
import tempfile
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
from main import app
from ultralytics.utils import ASSETS


def probar_api_yolo() -> None:
    ruta_img = os.path.join(str(ASSETS), "bus.jpg")
    ruta_evidencia_img = os.path.join(tempfile.gettempdir(), "yolo_api_anotada.jpg")

    with TestClient(app) as client:
        print("=" * 75)
        print(" 1. GET /")
        print("=" * 75)
        r_root = client.get("/")
        print(r_root.status_code, json.dumps(r_root.json(), ensure_ascii=False))
        assert r_root.status_code == 200

        print("\n" + "=" * 75)
        print(" 2. POST /detectar CON IMAGEN REAL (bus.jpg)")
        print("=" * 75)
        with open(ruta_img, "rb") as f:
            r_det = client.post(
                "/detectar?conf_minima=0.40",
                files={"archivo": ("bus.jpg", f, "image/jpeg")},
            )
        print("Status:", r_det.status_code)
        print(json.dumps(r_det.json(), indent=2, ensure_ascii=False))
        assert r_det.status_code == 200
        assert r_det.json()["total_objetos"] > 0

        print("\n" + "=" * 75)
        print(" 3. POST /detectar/imagen-anotada")
        print("=" * 75)
        with open(ruta_img, "rb") as f:
            r_img = client.post(
                "/detectar/imagen-anotada?conf_minima=0.40",
                files={"archivo": ("bus.jpg", f, "image/jpeg")},
            )
        assert r_img.status_code == 200
        os.makedirs(os.path.dirname(ruta_evidencia_img), exist_ok=True)
        with open(ruta_evidencia_img, "wb") as out:
            out.write(r_img.content)
        print(f"Imagen anotada guardada en: {ruta_evidencia_img} ({len(r_img.content)} bytes)")

        print("\n" + "=" * 75)
        print(" 4. VALIDACIÓN ARCHIVO INVÁLIDO (ESPERADO 400)")
        print("=" * 75)
        r_err = client.post(
            "/detectar",
            files={"archivo": ("invalido.txt", b"no es una imagen", "text/plain")},
        )
        print("Status esperado 400 -> recibido:", r_err.status_code, r_err.json())
        assert r_err.status_code == 400


if __name__ == "__main__":
    probar_api_yolo()
