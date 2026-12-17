import os
import pickle
from contextlib import asynccontextmanager
from typing import Dict, List
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

modelo_academico = None
COLUMNAS_MODELO = [
    "age",
    "studytime",
    "failures",
    "freetime",
    "goout",
    "absences",
    "G1",
    "G2",
]


def cargar_modelo() -> None:
    global modelo_academico
    ruta = os.path.join(os.path.dirname(__file__), "modelos", "modelo_academico.pkl")
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"Modelo no encontrado en {ruta}. Ejecute primero entrenar_academico.py"
        )
    with open(ruta, "rb") as f:
        modelo_academico = pickle.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        cargar_modelo()
    except Exception as exc:
        print(f"[ADVERTENCIA] Error cargando modelo académico: {exc}")
    yield


app = FastAPI(
    title="API de Predicción de Aprobación Académica (Reto ML)",
    description=(
        "Segunda API con dataset real del UCI Machine Learning Repository "
        "(Student Performance - student-por.csv) y Random Forest."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


class EstudianteUCIInput(BaseModel):
    age: int = Field(..., ge=15, le=25, description="Edad del estudiante", json_schema_extra={"example": 17})
    studytime: int = Field(
        ..., ge=1, le=4,
        description="Tiempo de estudio semanal (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)",
        json_schema_extra={"example": 2},
    )
    failures: int = Field(
        ..., ge=0, le=4,
        description="Cantidad de materias reprobadas previamente (0 a 4)",
        json_schema_extra={"example": 0},
    )
    freetime: int = Field(
        ..., ge=1, le=5,
        description="Tiempo libre después de clases (1: muy bajo a 5: muy alto)",
        json_schema_extra={"example": 3},
    )
    goout: int = Field(
        ..., ge=1, le=5,
        description="Salidas con amigos (1: muy poco a 5: mucho)",
        json_schema_extra={"example": 2},
    )
    absences: int = Field(
        ..., ge=0, le=93,
        description="Número de inasistencias registradas",
        json_schema_extra={"example": 4},
    )
    G1: int = Field(
        ..., ge=0, le=20,
        description="Nota del primer periodo académico (0 a 20)",
        json_schema_extra={"example": 13},
    )
    G2: int = Field(
        ..., ge=0, le=20,
        description="Nota del segundo periodo académico (0 a 20)",
        json_schema_extra={"example": 14},
    )


class ResultadoAprobacionOutput(BaseModel):
    codigo_resultado: int = Field(description="1: Aprobado, 0: En riesgo de reprobación")
    estado_aprobacion: str
    probabilidad_aprobacion: float
    probabilidad_reprobacion: float
    alertas_pedagogicas: List[str]


@app.get("/", tags=["General"])
def inicio() -> Dict[str, str]:
    return {
        "servicio": "API de Predicción de Aprobación Académica",
        "dataset_origen": "UCI Machine Learning Repository - Student Performance (student-por.csv)",
        "algoritmo": "RandomForestClassifier",
        "documentacion": "/docs",
    }


@app.post(
    "/predecir",
    response_model=ResultadoAprobacionOutput,
    status_code=status.HTTP_200_OK,
    tags=["Predicción Académica"],
)
def predecir_aprobacion(datos: EstudianteUCIInput) -> ResultadoAprobacionOutput:
    global modelo_academico
    if modelo_academico is None:
        try:
            cargar_modelo()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Modelo no disponible en el servidor: {exc}",
            ) from exc

    try:
        registro = pd.DataFrame([datos.model_dump()], columns=COLUMNAS_MODELO)
        pred = int(modelo_academico.predict(registro)[0])
        probs = modelo_academico.predict_proba(registro)[0]
        prob_reprobar = round(float(probs[0]) * 100, 2)
        prob_aprobar = round(float(probs[1]) * 100, 2)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error ejecutando inferencia: {exc}",
        ) from exc

    alertas = []
    if datos.failures > 0:
        alertas.append("Antecedente de materias reprobadas anteriormente.")
    if datos.absences > 10:
        alertas.append("Número elevado de inasistencias.")
    if datos.G2 < 10:
        alertas.append("Nota del segundo periodo inferior al mínimo aprobatorio (10/20).")

    if pred == 1:
        estado = "Pronóstico favorable: aprobación estimada"
        if not alertas:
            alertas.append("Buen desempeño sostenido; continuar con el ritmo de estudio.")
    else:
        estado = "Pronóstico de riesgo: probable reprobación"
        alertas.append("Se recomienda refuerzo académico inmediato.")

    return ResultadoAprobacionOutput(
        codigo_resultado=pred,
        estado_aprobacion=estado,
        probabilidad_aprobacion=prob_aprobar,
        probabilidad_reprobacion=prob_reprobar,
        alertas_pedagogicas=alertas,
    )
