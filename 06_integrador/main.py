import os
from typing import Dict, List, Literal, Optional
import requests
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))

HISTORIAL_SESIONES: Dict[str, List[Dict[str, str]]] = {}

INSTRUCCIONES_MODO = {
    "explicar": (
        "Explica el concepto de programación de forma clara y sencilla en español, "
        "en 3 o 4 líneas directas, con un ejemplo corto de código."
    ),
    "corregir_error": (
        "Identifica la causa del error de programación en español, explica cómo corregirlo "
        "y muestra el fragmento corregido de forma breve."
    ),
    "ejemplo_codigo": (
        "Entrega una explicación muy breve en español y un único ejemplo práctico de código "
        "limpio y funcional de máximo 10 líneas."
    ),
}

app = FastAPI(
    title="Proyecto Integrador B - Asistente Virtual de Programación",
    description=(
        "Asistente virtual local de programación desarrollado con Python, FastAPI, "
        "Ollama y Llama 3.2 con soporte de historial por sesión."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConsultaProgramacionInput(BaseModel):
    pregunta: str = Field(
        ...,
        description="Pregunta, duda o fragmento con error sobre programación",
        json_schema_extra={"example": "¿Cómo recorrer una lista con enumerate en Python?"},
    )
    lenguaje: str = Field(
        default="Python",
        description="Lenguaje o tecnología de la consulta (Python, JavaScript, SQL, etc.)",
    )
    modo: Literal["explicar", "corregir_error", "ejemplo_codigo"] = Field(
        default="explicar",
        description="Tipo de ayuda solicitada al asistente",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Identificador opcional para mantener historial entre consultas",
        json_schema_extra={"example": "edwin-sesion-1"},
    )
    temperatura: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Nivel de creatividad del modelo",
    )

    @field_validator("pregunta")
    @classmethod
    def validar_pregunta(cls, valor: str) -> str:
        texto = valor.strip()
        if len(texto) < 3:
            raise ValueError("La pregunta no puede estar vacía ni tener menos de 3 caracteres.")
        if len(texto) > 2000:
            raise ValueError("La pregunta no puede superar los 2000 caracteres.")
        return texto

    @field_validator("lenguaje")
    @classmethod
    def validar_lenguaje(cls, valor: str) -> str:
        texto = valor.strip()
        return texto if texto else "Python"


class RespuestaProgramacionOutput(BaseModel):
    modelo: str
    lenguaje: str
    modo: str
    session_id: Optional[str]
    mensajes_en_sesion: int
    pregunta: str
    respuesta: str
    tiempo_total_ms: float


def construir_system_prompt(lenguaje: str, modo: str) -> str:
    regla_modo = INSTRUCCIONES_MODO[modo]
    return (
        f"Eres un asistente virtual de programación especializado en {lenguaje} "
        "para estudiantes de Análisis y Desarrollo de Software.\n"
        f"{regla_modo}\n"
        "No inventes librerías ni funciones inexistentes."
    )


@app.get("/", tags=["General"])
def inicio():
    return {
        "proyecto": "Proyecto B - Asistente Virtual de Programación",
        "estado": "Operativo",
        "modelo": OLLAMA_MODEL,
        "ollama_url": OLLAMA_CHAT_URL,
        "modos_disponibles": list(INSTRUCCIONES_MODO.keys()),
        "documentacion": "/docs",
    }


@app.get("/salud", tags=["General"])
def verificar_salud_ollama():
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=5)
        if resp.status_code != 200:
            return {"estado": "error_ollama", "http_status": resp.status_code}
        modelos = [m.get("name") for m in resp.json().get("models", [])]
        disponible = any(OLLAMA_MODEL in nombre for nombre in modelos if nombre)
        return {
            "estado": "ok",
            "ollama_activo": True,
            "modelo_objetivo": OLLAMA_MODEL,
            "modelo_disponible": disponible,
            "modelos_instalados": modelos,
        }
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Ollama no está disponible en {OLLAMA_BASE_URL}: {exc}",
        ) from exc


@app.post(
    "/asistente/preguntar",
    response_model=RespuestaProgramacionOutput,
    status_code=status.HTTP_200_OK,
    tags=["Asistente de Programación"],
)
def preguntar_asistente(consulta: ConsultaProgramacionInput):
    system_prompt = construir_system_prompt(consulta.lenguaje, consulta.modo)
    mensajes: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    sesion_limpia = consulta.session_id.strip() if consulta.session_id else None
    historial_previo: List[Dict[str, str]] = []
    if sesion_limpia:
        historial_previo = HISTORIAL_SESIONES.get(sesion_limpia, [])[-6:]
        mensajes.extend(historial_previo)

    mensaje_usuario = {
        "role": "user",
        "content": f"[Lenguaje: {consulta.lenguaje} | Modo: {consulta.modo}]\n{consulta.pregunta}",
    }
    mensajes.append(mensaje_usuario)

    cuerpo_ollama = {
        "model": OLLAMA_MODEL,
        "messages": mensajes,
        "options": {
            "temperature": consulta.temperatura,
            "num_predict": 400,
        },
        "stream": False,
    }

    try:
        resp = requests.post(OLLAMA_CHAT_URL, json=cuerpo_ollama, timeout=OLLAMA_TIMEOUT)
        if resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Ollama devolvió estado {resp.status_code}: {resp.text}",
            )

        data = resp.json()
        contenido = data.get("message", {}).get("content", "").strip()
        if not contenido:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="El modelo devolvió una respuesta vacía.",
            )

        total_ms = round(data.get("total_duration", 0) / 1_000_000.0, 2)

        cantidad_mensajes = 2
        if sesion_limpia:
            historial_actualizado = HISTORIAL_SESIONES.setdefault(sesion_limpia, [])
            historial_actualizado.append({"role": "user", "content": consulta.pregunta})
            historial_actualizado.append({"role": "assistant", "content": contenido})
            cantidad_mensajes = len(historial_actualizado)

        return RespuestaProgramacionOutput(
            modelo=OLLAMA_MODEL,
            lenguaje=consulta.lenguaje,
            modo=consulta.modo,
            session_id=sesion_limpia,
            mensajes_en_sesion=cantidad_mensajes,
            pregunta=consulta.pregunta,
            respuesta=contenido,
            tiempo_total_ms=total_ms,
        )

    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No se pudo conectar con Ollama en http://127.0.0.1:11434.",
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Ollama excedió el tiempo límite de {OLLAMA_TIMEOUT} segundos.",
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


@app.get("/asistente/historial/{session_id}", tags=["Sesiones"])
def obtener_historial(session_id: str):
    mensajes = HISTORIAL_SESIONES.get(session_id, [])
    return {
        "session_id": session_id,
        "total_mensajes": len(mensajes),
        "mensajes": mensajes,
    }


@app.delete("/asistente/historial/{session_id}", tags=["Sesiones"])
def limpiar_historial(session_id: str):
    eliminado = HISTORIAL_SESIONES.pop(session_id, None)
    return {
        "session_id": session_id,
        "limpiado": eliminado is not None,
    }
