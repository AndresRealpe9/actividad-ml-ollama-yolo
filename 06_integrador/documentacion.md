# Proyecto Integrador (Opción B): Asistente Virtual de Programación

| Campo | Detalle |
| :--- | :--- |
| **Aprendiz:** | Edwin Andres Realpe |
| **Programa:** | Análisis y Desarrollo de Software |
| **Proyecto elegido:** | **Opción B — Asistente virtual de programación con Ollama y Llama 3.2** |
| **Fecha:** | 16 de diciembre de 2026 |

---

## 1. Problemática Identificada (Punto 60)
Durante la formación en Análisis y Desarrollo de Software, los aprendices enfrentan dudas frecuentes sobre sintaxis, manejo de librerías y errores de código cuando practican fuera del horario de clase. Depender únicamente de asistentes en la nube tiene desventajas claras: requiere conexión continua a Internet, suele implicar costos o límites de uso y envía fragmentos de código propio a servidores externos.

## 2. Objetivo de la Aplicación (Punto 61)
Construir un **Asistente Virtual de Programación local** con **Python, FastAPI y Ollama (Llama 3.2)** que responda preguntas de programación, adapte sus respuestas según el lenguaje y el modo elegido (`explicar`, `corregir_error`, `ejemplo_codigo`), conserve contexto conversacional mediante sesiones (`session_id`) y maneje correctamente errores de entrada, desconexión o tiempo de espera.

## 3. Investigación de la Tecnología Seleccionada (Punto 62)
* **Ollama (`POST /api/chat`):** expone un servidor HTTP local en `http://127.0.0.1:11434` que permite mantener conversaciones estructuradas mediante el arreglo `messages` con roles `system` (reglas del tutor), `user` (consulta del aprendiz) y `assistant` (respuestas previas). Fuente: https://github.com/ollama/ollama/blob/main/docs/api.md
* **Llama 3.2 (`1B` / `1.3 GB`):** modelo de lenguaje compacto optimizado para equipos locales. En este computador corre al 100 % en CPU, por lo que `num_predict` se ajustó a `400` y `OLLAMA_TIMEOUT` a `180` segundos para evitar cortes por tiempo.
* **FastAPI + Pydantic:** permite validar entradas estrictas (`@field_validator` para evitar preguntas vacías o de solo espacios), limitar los modos con `Literal[...]` y documentar automáticamente los endpoints en `/docs`. Fuente: https://fastapi.tiangolo.com/

## 4. Datos y Recursos Necesarios (Punto 63)
* **Motor LLM local:** Ollama (`0.40.22`) ejecutándose localmente en el puerto `11434`.
* **Modelo descargado:** `llama3.2` (`llama3.2:1b`, `1.3 GB`).
* **Entorno Python:** entorno virtual compartido `venv` con Python `3.12.10` (`fastapi`, `uvicorn`, `pydantic`, `requests`, `httpx`).
* **Memoria de sesión en servidor:** diccionario `HISTORIAL_SESIONES` en memoria para conservar los últimos turnos de cada `session_id` (límite de últimos 6 mensajes enviados al modelo por consulta para no saturar la ventana en CPU).

---

## 5. Arquitectura y Funcionamiento (Puntos 64 y 66)

```mermaid
flowchart LR
    Cliente["Swagger / Postman / Cliente HTTP"] -->|JSON POST /asistente/preguntar| API["FastAPI (06_integrador/main.py)"]
    API -->|Valida entrada| Pydantic["Pydantic + field_validator"]
    API -->|Lee/Guarda contexto| Hist["HISTORIAL_SESIONES (en memoria)"]
    API -->|requests.post timeout=180| Ollama["Ollama Local (:11434/api/chat)"]
    Ollama -->|Inferencia en CPU| Llama["Modelo llama3.2"]
```

### Endpoints Implementados (`06_integrador/main.py`)
1. **`GET /`**: devuelve estado del proyecto, modelo configurado y modos disponibles (`explicar`, `corregir_error`, `ejemplo_codigo`).
2. **`GET /salud`**: consulta `GET http://127.0.0.1:11434/api/tags` y confirma si Ollama está encendido y si `llama3.2` está disponible.
3. **`POST /asistente/preguntar`**:
   * Construye el `system_prompt` dinámico en `construir_system_prompt(lenguaje, modo)`.
   * Si se envía `session_id`, recupera los últimos 6 mensajes previos de `HISTORIAL_SESIONES`, añade la pregunta del usuario y guarda tanto la pregunta como la respuesta del asistente.
   * Maneja errores devolviendo códigos HTTP estándar: `422` (pregunta vacía), `503` (Ollama apagado), `504` (timeout), `502` (error HTTP o JSON inválido desde Ollama).
4. **`GET /asistente/historial/{session_id}`** y **`DELETE /asistente/historial/{session_id}`**: consultan o reinician el historial de una sesión.

### Cómo Ejecutarlo (en Git Bash)
```bash
source venv/Scripts/activate
uvicorn 06_integrador.main:app --port 8080
```
Luego abre `http://127.0.0.1:8080/docs` o importa [evidencias/postman_collection.json](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/postman_collection.json).

---

## 6. Pruebas Realizadas y Evidencias Reales (Puntos 65 y 67)

Todas las pruebas se ejecutaron con `06_integrador/test_suite.py` y un servidor `uvicorn` real sobre `http://127.0.0.1:8080` (salida completa en [evidencias/fase6_integrador_consola.txt](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/fase6_integrador_consola.txt)):

| Prueba ejecutada | Resultado real observado |
| :--- | :--- |
| `GET /` y `GET /salud` | `200 OK` (`ollama_activo: true`, `modelo_disponible: true`) |
| Pregunta solo con espacios (`"   "`) | `422 Unprocessable Entity` |
| Simulación Ollama apagado (`ConnectionError`) | `503 Service Unavailable` |
| Simulación tiempo agotado (`Timeout`) | `504 Gateway Timeout` |
| Consulta 1 con `session_id="edwin-test"` (`ejemplo_codigo`, Python `enumerate`) | `200 OK`, `mensajes_en_sesion: 2`, `tiempo_total_ms: 38993.51` (~39.0 s) |
| Consulta 2 en la misma sesión (`"¿para qué sirve start=1?"`, `explicar`) | `200 OK`, `mensajes_en_sesion: 4`, mantuvo el contexto de la lista de frutas anterior, `tiempo_total_ms: 29722.73` (~29.7 s) |
| `GET` y `DELETE /asistente/historial/edwin-test` | `200 OK` (`total_mensajes=4` y `limpiado: True`) |
| Servidor `uvicorn` en vivo (`:8080/asistente/preguntar`, pregunta sobre `len()`) | `200 OK`, `tiempo_total_ms: 2361.44` (~2.4 s con modelo precargado en RAM) |

* **Pendiente por el aprendiz:** Probar los endpoints del Proyecto B desde la interfaz de escritorio de **Postman** usando la carpeta `Fase 6 - Proyecto Integrador B (Puerto 8080)` de [postman_collection.json](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/postman_collection.json) y realizar la sustentación oral.
