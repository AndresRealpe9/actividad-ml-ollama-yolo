import os

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".yolo")
)

from typing import List, Dict
import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException, status, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from ultralytics import YOLO

modelo_yolo = YOLO(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "yolov8n.pt")))

app = FastAPI(
    title="API de Visión Artificial con YOLOv8",
    description="Microservicio con FastAPI y YOLOv8 para detección de objetos en imágenes.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class BoundingBox(BaseModel):
    x1: int = Field(description="Coordenada X superior izquierda")
    y1: int = Field(description="Coordenada Y superior izquierda")
    x2: int = Field(description="Coordenada X inferior derecha")
    y2: int = Field(description="Coordenada Y inferior derecha")


class DeteccionItem(BaseModel):
    objeto: str = Field(description="Nombre de la clase detectada")
    clase_id: int = Field(description="Identificador numérico de la clase en COCO")
    confianza: float = Field(description="Nivel de certeza (0.0 a 1.0)")
    porcentaje_confianza: str = Field(description="Porcentaje formateado")
    bbox: BoundingBox = Field(description="Coordenadas espaciales del recuadro")


class ReporteDeteccionOutput(BaseModel):
    total_objetos: int = Field(description="Cantidad total de objetos detectados")
    resumen_por_clase: Dict[str, int] = Field(description="Conteo por categoría")
    detecciones: List[DeteccionItem] = Field(description="Lista de detecciones")


def decodificar_imagen(archivo_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(archivo_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="El archivo enviado no es una imagen válida o está dañado.",
        )
    return img


@app.get("/", tags=["General"])
def inicio():
    return {
        "servicio": "API de Detección de Objetos con YOLOv8",
        "modelo": "yolov8n.pt",
        "clases_soportadas": len(modelo_yolo.names),
        "documentacion": "/docs",
    }


@app.post("/detectar", response_model=ReporteDeteccionOutput, tags=["Visión Artificial"])
async def detectar_objetos_json(
    archivo: UploadFile = File(..., description="Archivo de imagen (JPEG, PNG)"),
    conf_minima: float = Query(0.40, ge=0.1, le=1.0, description="Umbral mínimo de confianza"),
):
    contenido = await archivo.read()
    imagen = decodificar_imagen(contenido)

    resultados = modelo_yolo(imagen, conf=conf_minima, verbose=False)
    r = resultados[0]

    detecciones_list = []
    resumen = {}

    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        nombre_clase = modelo_yolo.names[cls_id]

        resumen[nombre_clase] = resumen.get(nombre_clase, 0) + 1

        detecciones_list.append(
            DeteccionItem(
                objeto=nombre_clase,
                clase_id=cls_id,
                confianza=round(conf, 4),
                porcentaje_confianza=f"{conf * 100:.1f}%",
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
            )
        )

    return ReporteDeteccionOutput(
        total_objetos=len(detecciones_list),
        resumen_por_clase=resumen,
        detecciones=detecciones_list,
    )


@app.post("/detectar/imagen-anotada", tags=["Visión Artificial"])
async def detectar_y_anotar_imagen(
    archivo: UploadFile = File(...),
    conf_minima: float = Query(0.40, ge=0.1, le=1.0),
):
    contenido = await archivo.read()
    imagen = decodificar_imagen(contenido)

    resultados = modelo_yolo(imagen, conf=conf_minima, verbose=False)
    img_anotada = resultados[0].plot()

    exito, buffer = cv2.imencode(".jpg", img_anotada)
    if not exito:
        raise HTTPException(status_code=500, detail="Error al codificar imagen anotada.")

    return Response(content=buffer.tobytes(), media_type="image/jpeg")
