# Guion de Sustentación Técnica — Proyecto B (Asistente Virtual de Programación)

**Aprendiz:** Edwin Andres Realpe  
**Proyecto:** Asistente Virtual de Programación (`06_integrador/main.py`)  

---

## 1. Resumen Para Exponer en 2 Minutos

1. **Problema:** Como aprendices de software muchas veces nos trabamos con errores de código o dudas fuera de clase, y depender de herramientas en la nube exige Internet, suscripciones o exponer código privado.
2. **Solución (Opción B):** Creé una API REST con **FastAPI** conectada localmente a **Ollama** con el modelo **Llama 3.2** (`http://127.0.0.1:11434/api/chat`).
3. **Qué hace diferente frente a un endpoint simple:**
   * Permite escoger el **lenguaje** (`Python`, `SQL`, etc.) y el **modo** de respuesta (`explicar`, `corregir_error`, `ejemplo_codigo`), ajustando automáticamente el prompt del rol `system`.
   * Soporta **historial por sesión (`session_id`)** para hacer preguntas de seguimiento sobre el ejemplo anterior.
   * Valida entradas vacías con **Pydantic** (`422`) y captura fallas de **Ollama apagado (`503`)**, **timeout (`504`)** o **JSON inválido (`502`)**.

---

## 2. Preguntas Probables en la Sustentación (Basadas en Tu Código Real)

### 1. ¿Cómo evita tu API que el usuario envíe preguntas vacías o con solo espacios?
> **Respuesta basada en líneas 75–83 de `06_integrador/main.py`:**  
> En la clase Pydantic `ConsultaProgramacionInput` definí un `@field_validator("pregunta")` llamado `validar_pregunta`. Aplica `valor.strip()` para quitar espacios al inicio y al final; si quedan menos de 3 caracteres o más de 2000, lanza `ValueError` y FastAPI devuelve automáticamente un error HTTP **422** antes de llamar a Ollama.

### 2. ¿Cómo logra el asistente recordar la pregunta anterior dentro de una misma sesión?
> **Respuesta basada en líneas 14 y 157–168, 198–202 de `06_integrador/main.py`:**  
> Uso un diccionario en memoria llamado `HISTORIAL_SESIONES`. Cuando llega un `session_id`, recupero los últimos 6 mensajes guardados (`HISTORIAL_SESIONES.get(sesion_limpia, [])[-6:]`), los agrego a la lista `mensajes` después del `system_prompt` y antes de la pregunta actual. Cuando Ollama responde, guardo el turno del usuario y del asistente en ese diccionario para la siguiente petición.

### 3. ¿Para qué sirven los tres roles que envías en `messages` (`system`, `user`, `assistant`)?
> **Respuesta basada en líneas 103–110, 155, 163–167 y 200–201 de `06_integrador/main.py`:**  
> - `system`: le indica al modelo quién es y cómo responder según `INSTRUCCIONES_MODO` (`explicar`, `corregir_error` o `ejemplo_codigo`).  
> - `user`: contiene la pregunta del usuario (y los turnos previos del usuario si hay `session_id`).  
> - `assistant`: contiene las respuestas anteriores del modelo en el historial para mantener coherencia en preguntas de seguimiento.

### 4. ¿Por qué pusiste `stream=False` y `timeout=180` en `requests.post()`?
> **Respuesta basada en líneas 12, 176 y 180 de `06_integrador/main.py`:**  
> Con `stream=False` Ollama espera a generar la respuesta completa y la devuelve en un único JSON que leo directo con `resp.json()`. Y puse `OLLAMA_TIMEOUT=180` porque en este equipo `llama3.2` corre al 100 % en CPU (sin GPU dedicada) y una respuesta completa puede tardar entre 20 y 40 segundos en frío; si pusiera un timeout muy bajo se cortaría la petición, pero si Ollama se cuelga el servidor igual corta a los 180 segundos devolviendo HTTP **504**.

### 5. ¿Qué pasa si intento usar la API cuando Ollama está cerrado?
> **Respuesta basada en líneas 125–144 y 215–219 de `06_integrador/main.py`:**  
> El endpoint `GET /salud` consulta `/api/tags` y si falla devuelve **503 Service Unavailable**. De igual manera, en `/asistente/preguntar`, el bloque `except requests.exceptions.ConnectionError` captura el fallo de conexión y devuelve HTTP **503** con un mensaje claro en lugar de tumbar el servidor.
