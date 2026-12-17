import os
import pickle
from contextlib import asynccontextmanager
from typing import Dict, List
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

modelo_estres = None
COLUMNAS_MODELO = [
    "horas_sueno",
    "horas_trabajo",
    "actividad_fisica",
    "nivel_cansancio",
]


def obtener_ruta_modelo() -> str:
    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "01_ml_estres",
            "modelos",
            "modelo_estres.pkl",
        )
    )


def cargar_modelo_en_memoria() -> None:
    global modelo_estres
    ruta = obtener_ruta_modelo()
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontró el archivo del modelo en: {ruta}. "
            "Ejecute primero 01_ml_estres/01_entrenamiento_estres.py"
        )
    with open(ruta, "rb") as f:
        modelo_estres = pickle.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        cargar_modelo_en_memoria()
    except Exception as exc:
        print(f"[ADVERTENCIA] No se pudo precargar el modelo al iniciar: {exc}")
    yield


app = FastAPI(
    title="API de Predicción del Nivel de Estrés",
    description="Servicio web con FastAPI, Pydantic y Scikit-learn para predecir estrés (bajo, medio o alto).",
    version="1.1.0",
    lifespan=lifespan,
)


class DatosEstresInput(BaseModel):
    horas_sueno: float = Field(
        ..., ge=0.0, le=24.0, description="Horas diarias de sueño", json_schema_extra={"example": 6.5}
    )
    horas_trabajo: float = Field(
        ..., ge=0.0, le=24.0, description="Horas diarias de trabajo o estudio", json_schema_extra={"example": 9.0}
    )
    actividad_fisica: float = Field(
        ..., ge=0.0, le=12.0, description="Horas diarias dedicadas a actividad física", json_schema_extra={"example": 1.0}
    )
    nivel_cansancio: float = Field(
        ..., ge=0.0, le=10.0, description="Nivel subjetivo de cansancio (0 a 10)", json_schema_extra={"example": 5.5}
    )


class DiagnosticoEstresOutput(BaseModel):
    nivel_estres: str = Field(description="Categoría estimada: bajo, medio o alto")
    probabilidades: Dict[str, float] = Field(description="Probabilidad porcentual por clase")
    interpretacion: str = Field(description="Explicación legible del resultado")
    recomendaciones: List[str] = Field(description="Sugerencias básicas según el nivel predicho")


@app.get("/", tags=["General"])
def inicio() -> Dict[str, str]:
    return {
        "servicio": "API de Predicción del Nivel de Estrés",
        "estado": "Activo",
        "version": "1.1.0",
        "documentacion": "/docs",
    }


@app.get("/salud", tags=["General"])
def verificar_salud() -> Dict[str, object]:
    return {
        "estado": "ok" if modelo_estres is not None else "modelo_no_cargado",
        "modelo_cargado": modelo_estres is not None,
    }


@app.post(
    "/predecir",
    response_model=DiagnosticoEstresOutput,
    status_code=status.HTTP_200_OK,
    tags=["Predicción"],
)
def predecir_estres(datos: DatosEstresInput) -> DiagnosticoEstresOutput:
    global modelo_estres
    if modelo_estres is None:
        try:
            cargar_modelo_en_memoria()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Modelo no disponible en el servidor: {exc}",
            ) from exc

    try:
        registro = pd.DataFrame(
            [{
                "horas_sueno": datos.horas_sueno,
                "horas_trabajo": datos.horas_trabajo,
                "actividad_fisica": datos.actividad_fisica,
                "nivel_cansancio": datos.nivel_cansancio,
            }],
            columns=COLUMNAS_MODELO,
        )

        prediccion = str(modelo_estres.predict(registro)[0])
        probs_raw = modelo_estres.predict_proba(registro)[0]
        clases = [str(c) for c in modelo_estres.classes_]
        mapa_probs = {
            clase: round(float(prob) * 100, 2)
            for clase, prob in zip(clases, probs_raw)
        }
        probs_ordenadas = {
            clave: mapa_probs.get(clave, 0.0)
            for clave in ("bajo", "medio", "alto")
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error al realizar la predicción: {exc}",
        ) from exc

    if prediccion == "alto":
        interpretacion = "Nivel de estrés alto: se observa cansancio marcado o muy poco descanso."
        recomendaciones = [
            "Priorizar horas de sueño regulares y pausas activas.",
            "Reducir la sobrecarga laboral o académica en la medida de lo posible.",
            "Buscar acompañamiento de bienestar si los síntomas persisten.",
        ]
    elif prediccion == "medio":
        interpretacion = "Nivel de estrés moderado: conviene equilibrar trabajo, descanso y actividad física."
        recomendaciones = [
            "Procurar dormir al menos 7 horas diarias.",
            "Incluir pausas breves durante la jornada.",
            "Realizar actividad física ligera de forma regular.",
        ]
    else:
        interpretacion = "Nivel de estrés bajo: los hábitos actuales reflejan un buen equilibrio."
        recomendaciones = [
            "Mantener los horarios actuales de sueño y descanso.",
            "Conservar el hábito de actividad física.",
        ]

    return DiagnosticoEstresOutput(
        nivel_estres=prediccion,
        probabilidades=probs_ordenadas,
        interpretacion=interpretacion,
        recomendaciones=recomendaciones,
    )
