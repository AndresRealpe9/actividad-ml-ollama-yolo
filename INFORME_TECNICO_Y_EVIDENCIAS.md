# Informe Técnico y Evidencias — Actividad Práctica

| Campo | Información |
| :--- | :--- |
| **Programa de formación:** | Análisis y Desarrollo de Software |
| **Aprendiz:** | Edwin Andres Realpe |
| **Fecha:** | 16 de diciembre de 2026 |
| **Proyecto integrador elegido:** | **Proyecto B — Asistente virtual de programación (Ollama + Llama 3.2)** |
| **Entorno verificado:** | Windows · Git Bash · `venv` común con Python 3.12.10 |

---

## 1. Resumen de Entregables Desarrollados

1. **Documento de investigación completo:** [docs/investigacion.md](file:///j:/Programacion/VisualStudio/Machine%20Learning/docs/investigacion.md) (preguntas 1–12, 6 algoritmos, 10 instrucciones con líneas reales de tu código, preguntas 29–42 de Ollama, preguntas 48–59 de Visión/YOLO y fuentes consultadas reales).
2. **Entrenamiento y comparación ML:** carpeta `01_ml_estres/` con tu dataset real [dataset_estres.csv](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/data/dataset_estres.csv) (300 filas, clases `bajo`, `medio`, `alto`) y modelo serializado [modelo_estres.pkl](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/modelos/modelo_estres.pkl).
3. **APIs FastAPI de Machine Learning:**
   * Principal (estrés): [02_api_ml/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/02_api_ml/main.py).
   * Reto adicional (aprobación académica con dataset real **UCI Student Performance — `student-por.csv`**, 649 registros): [03_api_reto/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/03_api_reto/main.py).
4. **Ollama y Llama 3.2:**
   * API general: [04_ollama/api_ollama_general/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/04_ollama/api_ollama_general/main.py).
   * Reto especializado en Python: [04_ollama/reto_asistente_programacion/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/04_ollama/reto_asistente_programacion/main.py).
   * Colección de Postman: [evidencias/postman_collection.json](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/postman_collection.json).
5. **Visión artificial con YOLOv8, OpenCV y React:**
   * Cámara en vivo (salir con `Q`): [05_yolo/01_yolo_camara.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/05_yolo/01_yolo_camara.py).
   * Conteo de personas y explicación: [05_yolo/02_yolo_modelo_alternativo.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/05_yolo/02_yolo_modelo_alternativo.py) y [05_yolo/practica2_aplicacion.md](file:///j:/Programacion/VisualStudio/Machine%20Learning/05_yolo/practica2_aplicacion.md).
   * API YOLO FastAPI con CORS: [05_yolo/api_yolo/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/05_yolo/api_yolo/main.py).
   * Frontend React + Vite: [05_yolo/frontend_react/src/App.jsx](file:///j:/Programacion/VisualStudio/Machine%20Learning/05_yolo/frontend_react/src/App.jsx).
6. **Proyecto integrador (Opción B):** [06_integrador/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/06_integrador/main.py), [documentacion.md](file:///j:/Programacion/VisualStudio/Machine%20Learning/06_integrador/documentacion.md) y [sustentacion_tecnica.md](file:///j:/Programacion/VisualStudio/Machine%20Learning/06_integrador/sustentacion_tecnica.md).

---

## 2. Resultados Reales Verificados en Ejecución

### 2.1 Fase 2 — Dataset de Estrés (240 Train / 60 Test)
* **Modelo guardado (`LogisticRegression` dentro de `Pipeline` con `StandardScaler`):**
  * **Exactitud (`Accuracy`) en prueba:** `90.00%`
  * **Clase `bajo` (50 casos):** precision `0.92`, recall `0.98`, f1-score `0.95`
  * **Clase `medio` (9 casos):** precision `0.71`, recall `0.56`, f1-score `0.62`
  * **Clase `alto` (1 caso en prueba, 2 en entrenamiento):** precision `0.00`, recall `0.00`, f1-score `0.00`
* **Comparación en las mismas particiones (`03_comparacion_algoritmos.py`):**

| Algoritmo | Accuracy Train | Accuracy Test | Precision (W) | Recall (W) | F1-Score (W) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 88.75% | **90.00%** | 87.76% | 90.00% | **88.66%** | **52.55%** |
| **Random Forest** | 97.50% | 86.67% | 84.04% | 86.67% | 85.17% | 47.73% |
| **Decision Tree** | 95.83% | 78.33% | 73.49% | 78.33% | 75.72% | 33.93% |

### 2.2 Fase 3 — APIs FastAPI ML
* **API de estrés (`02_api_ml`):** probada con `TestClient` y `uvicorn` en vivo (`GET /`, `GET /salud`, `POST /predecir` -> `200`, validación Pydantic inválida -> `422`).
* **Reto API Académica (`03_api_reto`, dataset UCI `student-por.csv`):** `RandomForestClassifier` obtuvo **90.77% de Accuracy** (`130` casos de prueba; `Reprobado`: F1 `0.70`, `Aprobado`: F1 `0.95`). Probada con `TestClient` y `uvicorn` en vivo (`200` y `422`).

### 2.3 Fase 4 — Ollama + Llama 3.2
* Modelo `llama3.2` (`llama3.2:1b`, `1.3 GB`, corriendo en CPU) activo en `http://127.0.0.1:11434`.
* Pruebas con `TestClient` y `uvicorn` en vivo: validaciones `422` (pregunta vacía/espacios), `503` (simulación Ollama apagado), `504` (simulación timeout) y consultas reales exitosas (`200 OK` en ~20.5 s – 25.9 s).

### 2.4 Fase 5 — YOLO + FastAPI + React
* **Prácticas 1, 2 y 3 (validación en consola sobre `bus.jpg`, registro en [fase5_yolo_consola.txt](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/fase5_yolo_consola.txt)):**
  * **Práctica 1:** 4 objetos (`bus: 87.3%`, `person: 86.6%`, `person: 85.3%`, `person: 82.5%`).
  * **Práctica 2:** 3 personas detectadas (clase `0: person`, estado aforo `NORMAL`).
  * **Práctica 3:** `POST /detectar` (`200 OK`, `total_objetos: 4`), `POST /detectar/imagen-anotada` (`356175` bytes JPEG), archivo inválido (`400`).
* **Frontend React + Cámara Web en Vivo (`05_yolo/frontend_react/`):**
  * Compilado con `npm.cmd run build` (`vite build` -> `dist/` generado en `1.30s`).
  * **Capturas reales de ejecución en vivo en el equipo del aprendiz:**
    * Terminal VS Code (`uvicorn 05_yolo.api_yolo.main:app --port 8004`, `POST /detectar?conf_minima=0.40 -> 200 OK`): [01_uvicorn_api_yolo_terminal.png](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/01_uvicorn_api_yolo_terminal.png).
    * Detección de objetos en cámara (`bottle: 41.0%`, `remote: 46.6%`, `324 ms`): [02_react_yolo_objetos_camara.jpg](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/02_react_yolo_objetos_camara.jpg).
    * Detección múltiple (`bottle: 67.6%`, `person: 59.3%`, `remote: 44.7%`, `183 ms`): [03_react_yolo_multiple_camara.jpg](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/03_react_yolo_multiple_camara.jpg).
    * Detección en tiempo real de persona (`person: 89.7%`, `117 ms`): [04_react_yolo_persona_camara.jpg](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/04_react_yolo_persona_camara.jpg).

### 2.5 Fase 6 — Proyecto Integrador B
* Probado con `06_integrador/test_suite.py` y `uvicorn` en vivo (`:8080`): salud (`200`), errores (`422`, `503`, `504`), sesión conversacional multi-turno (`mensajes_en_sesion` pasando de `2` a `4` recordando contexto previo), consulta/limpieza de historial y respuesta en vivo.

*(Todos los registros completos están en [evidencias/](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias)).*

---

## 3. Dificultades Reales Encontradas y Soluciones

| Dificultad real encontrada | Causa observada | Solución aplicada |
| :--- | :--- | :--- |
| **Versión de Python en el sistema** | El `python` global apuntaba a Python `3.15.0` sin entorno virtual en el proyecto. | Se creó un entorno virtual común `venv` usando Python `3.12.10` ya instalado en el equipo y se reentrenaron allí los modelos `.pkl`. |
| **Desbalance extremo de la clase `alto` en `dataset_estres.csv`** | De 300 registros reales, solo 3 tienen etiqueta `alto` (2 en entrenamiento y 1 en prueba). | Se conservó `stratify=y` y `Pipeline(StandardScaler + LogisticRegression)` sin alterar ni inventar filas, documentando por qué el recall de `alto` fue `0.00`. |
| **Tiempos de espera (`504 Timeout`) en Ollama** | `ollama ps` mostró que `llama3.2` se ejecuta 100 % en CPU (~4.4 tokens/s), superando los límites iniciales de 60 s y 90 s. | Se ajustó `OLLAMA_TIMEOUT=180`, se limitó `num_predict` a `400` y se hicieron prompts concisos, logrando respuestas completas en ~20–40 s. |
| **Colisión de importación en `probar_asistentes.py`** | Dos microservicios distintos tenían un archivo llamado `main.py`, causando `ImportError`. | Se cargaron de forma aislada con `importlib.util.spec_from_file_location`. |
| **Permisos en configuración global de Ultralytics** | Al importar `ultralytics` intentaba escribir en `AppData\Roaming\Ultralytics\settings.json`. | Se definió `os.environ["YOLO_CONFIG_DIR"]` hacia la carpeta local `.yolo` antes de importar `ultralytics`. |
| **Bloqueo de `npm.ps1` en PowerShell** | La política de ejecución de scripts de Windows bloqueaba `npm.ps1`. | Se usó `npm.cmd` para instalar paquetes y compilar el frontend React con Vite. |

### Espacio para Dificultades Propias del Aprendiz (Edwin Andres Realpe)
* *(Espacio reservado para que anotes cualquier dificultad que encuentres al probar la cámara física, grabar tu video corto o enviar peticiones desde Postman en tu equipo):*
  * Dificultad: `_______________________________________________________________`
  * Solución: `_________________________________________________________________`

---

## 4. Preguntas Probables de Sustentación (Basadas en Todo el Código)

1. **¿Cómo evitas la fuga de datos (*data leakage*) en `01_ml_estres/01_entrenamiento_estres.py`?**
   * En las líneas 39–41 se divide primero en `X_train` y `X_test` (`train_test_split(..., stratify=y)`). Luego, en las líneas 52–57 se usa un `Pipeline([("escalador", StandardScaler()), ("clasificador", LogisticRegression(...))])`. Al ejecutar `modelo.fit(X_train, y_train)`, `StandardScaler` calcula la media y desviación estándar **únicamente** con `X_train`, y al evaluar con `modelo.predict(X_test)` aplica esa transformación sin volver a aprender de `X_test`.
2. **¿Por qué guardaste un `Pipeline` completo en `modelo_estres.pkl` en lugar de guardar solo `LogisticRegression`?**
   * Porque así [02_predecir_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/02_predecir_estres.py) y [02_api_ml/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/02_api_ml/main.py) aplican automáticamente el mismo `StandardScaler` sobre cada nuevo dato en JSON antes de predecir, con un único `pickle.load()`.
3. **¿De dónde proviene el dataset de tu segunda API en `03_api_reto/` y qué predice?**
   * Proviene del repositorio oficial **UCI Machine Learning Repository** (`student-por.csv`, 649 estudiantes reales). En [03_api_reto/entrenar_academico.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/03_api_reto/entrenar_academico.py) predice `aprobado` (`1` si `G3 >= 10`, `0` si reprueba) usando `RandomForestClassifier` con 8 variables (`age`, `studytime`, `failures`, `freetime`, `goout`, `absences`, `G1`, `G2`).
4. **¿Qué ocurre en `04_ollama/` y `06_integrador/` si el usuario manda espacios vacíos o si Ollama está apagado?**
   * El `@field_validator` de Pydantic hace `.strip()` y rechaza cadenas vacías devolviendo HTTP `422`. Si Ollama está apagado, `except requests.exceptions.ConnectionError` devuelve HTTP `503`. Si tarda más de `180` segundos, `except requests.exceptions.Timeout` devuelve HTTP `504`.
5. **¿Cómo funciona el reto de React con la API de YOLO en `05_yolo/`?**
   * En [05_yolo/frontend_react/src/App.jsx](file:///j:/Programacion/VisualStudio/Machine%20Learning/05_yolo/frontend_react/src/App.jsx), `navigator.mediaDevices.getUserMedia` abre la cámara en `<video>`. Cada 400 ms `enviarFotograma` copia el frame a un canvas temporal, genera un Blob JPEG con `toBlob()` y lo envía vía `fetch` POST con `FormData` a `http://127.0.0.1:8004/detectar`. En [05_yolo/api_yolo/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/05_yolo/api_yolo/main.py) se habilitó `CORSMiddleware` para permitir la petición desde el navegador, y React dibuja los `bbox` recibidos sobre el `<canvas>` superpuesto.
6. **¿Cómo mantiene memoria de conversación tu Proyecto Integrador (Opción B)?**
   * En [06_integrador/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/06_integrador/main.py), el diccionario `HISTORIAL_SESIONES` almacena los mensajes previos por `session_id` y envía los últimos 6 turnos dentro del parámetro `messages` hacia `/api/chat` de Ollama junto con el `system` prompt adaptado al lenguaje y al modo (`explicar`, `corregir_error`, `ejemplo_codigo`).
