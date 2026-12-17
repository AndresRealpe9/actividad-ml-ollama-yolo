import os
from typing import Optional
import requests
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))

SYSTEM_PROMPT_PYTHON = (
    "Eres un tutor de programación en Python para estudiantes de Análisis y Desarrollo de Software.\n"
    "Responde siempre en español de forma breve y directa:\n"
    "1. Explica el concepto en 2 o 3 líneas sin introducción larga.\n"
    "2. Incluye un único ejemplo corto (5 a 8 líneas) y completo de código en Python.\n"
    "3. Indica un error común que conviene evitar."
)

app = FastAPI(
    title="Asistente Especializado en Python (Llama 3.2)",
    description="Microservicio con instrucciones de sistema específicas para apoyar el aprendizaje de Python.",
    version="1.1.0",
)


class ConsultaPythonInput(BaseModel):
    pregunta: str = Field(
        ...,
        description="Duda o pregunta sobre Python",
        json_schema_extra={"example": "¿Cómo se usa una comprensión de listas en Python con un ejemplo corto?"},
    )
    tema: Optional[str] = Field(
        default="Python general",
        description="Subtema (ej. Listas, Funciones, POO, FastAPI, Scikit-learn)",
    )
    temperatura: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Temperatura baja recomendada para explicaciones técnicas y código",
    )

    @field_validator("pregunta")
    @classmethod
    def validar_pregunta_no_vacia(cls, valor: str) -> str:
        texto = valor.strip()
        if len(texto) < 3:
            raise ValueError("La pregunta no puede estar vacía ni tener menos de 3 caracteres.")
        if len(texto) > 1500:
            raise ValueError("La pregunta no puede superar los 1500 caracteres.")
        return texto


class OrientacionOutput(BaseModel):
    modelo: str
    tema: str
    pregunta: str
    explicacion_y_codigo: str
    tiempo_respuesta_ms: float


@app.get("/", tags=["General"])
def inicio():
    return {
        "asistente": "Tutor Especializado en Python (Llama 3.2)",
        "estado": "Activo",
        "modelo": OLLAMA_MODEL,
        "documentacion": "/docs",
    }


@app.post("/orientar", response_model=OrientacionOutput, status_code=status.HTTP_200_OK, tags=["Tutoría Python"])
def orientar_aprendiz(consulta: ConsultaPythonInput):
    tema_limpio = (consulta.tema or "Python general").strip() or "Python general"
    prompt_usuario = f"[Tema: {tema_limpio}]\nPregunta: {consulta.pregunta}"

    cuerpo = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_PYTHON},
            {"role": "user", "content": prompt_usuario},
        ],
        "options": {
            "temperature": consulta.temperatura,
            "num_predict": 450,
        },
        "stream": False,
    }

    try:
        resp = requests.post(OLLAMA_URL, json=cuerpo, timeout=OLLAMA_TIMEOUT)
        if resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Error en Ollama ({resp.status_code}): {resp.text}",
            )

        data = resp.json()
        contenido = data.get("message", {}).get("content", "").strip()
        if not contenido:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Ollama devolvió una respuesta vacía.",
            )

        duracion_ms = data.get("total_duration", 0) / 1_000_000.0
        return OrientacionOutput(
            modelo=OLLAMA_MODEL,
            tema=tema_limpio,
            pregunta=consulta.pregunta,
            explicacion_y_codigo=contenido,
            tiempo_respuesta_ms=round(duracion_ms, 2),
        )

    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Servicio Ollama no disponible localmente en http://127.0.0.1:11434.",
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"La consulta excedió el tiempo límite ({OLLAMA_TIMEOUT} s).",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Respuesta JSON inválida desde Ollama.",
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error de comunicación con Ollama: {exc}",
        ) from exc
