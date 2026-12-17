import os
import requests
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))

app = FastAPI(
    title="API de Asistente IA con Ollama y Llama 3.2",
    description="Servicio web con FastAPI para consultar localmente el modelo Llama 3.2 mediante Ollama.",
    version="1.1.0",
)


class PreguntaInput(BaseModel):
    pregunta: str = Field(
        ...,
        description="Pregunta o solicitud para el modelo Llama 3.2",
        json_schema_extra={"example": "¿Qué es una API REST y para qué sirve?"},
    )
    temperatura: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Nivel de creatividad (0.0 más preciso, 1.0 más creativo)",
    )

    @field_validator("pregunta")
    @classmethod
    def validar_pregunta_no_vacia(cls, valor: str) -> str:
        texto = valor.strip()
        if len(texto) < 2:
            raise ValueError("La pregunta no puede estar vacía ni tener menos de 2 caracteres.")
        if len(texto) > 1000:
            raise ValueError("La pregunta no puede superar los 1000 caracteres.")
        return texto


class RespuestaOutput(BaseModel):
    modelo: str = Field(description="Nombre del modelo ejecutado")
    pregunta: str = Field(description="Pregunta validada del usuario")
    respuesta: str = Field(description="Respuesta generada por Llama 3.2")
    tiempo_total_ms: float = Field(description="Duración reportada por Ollama en milisegundos")


@app.get("/", tags=["General"])
def inicio():
    return {
        "servicio": "API Ollama + Llama 3.2",
        "modelo_configurado": OLLAMA_MODEL,
        "ollama_endpoint": OLLAMA_URL,
        "documentacion": "/docs",
    }


@app.post("/preguntar", response_model=RespuestaOutput, status_code=status.HTTP_200_OK, tags=["Chat IA"])
def responder_pregunta(payload: PreguntaInput):
    cuerpo_ollama = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": payload.pregunta,
            }
        ],
        "options": {
            "temperature": payload.temperatura,
            "num_predict": 400,
        },
        "stream": False,
    }

    try:
        resp = requests.post(OLLAMA_URL, json=cuerpo_ollama, timeout=OLLAMA_TIMEOUT)

        if resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Ollama respondió con código {resp.status_code}: {resp.text}",
            )

        data = resp.json()
        contenido = data.get("message", {}).get("content", "").strip()
        if not contenido:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Ollama devolvió una respuesta vacía.",
            )

        total_duration_ms = data.get("total_duration", 0) / 1_000_000.0
        return RespuestaOutput(
            modelo=OLLAMA_MODEL,
            pregunta=payload.pregunta,
            respuesta=contenido,
            tiempo_total_ms=round(total_duration_ms, 2),
        )

    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "No se pudo conectar con Ollama en http://127.0.0.1:11434. "
                "Verifique que Ollama esté abierto o ejecute 'ollama serve'."
            ),
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Tiempo de espera agotado ({OLLAMA_TIMEOUT} s) al consultar Ollama.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="La respuesta recibida de Ollama no es un JSON válido.",
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error de comunicación con Ollama: {exc}",
        ) from exc
