# Actividad Práctica: Machine Learning, Ollama y Visión Artificial con YOLO

**Aprendiz:** Edwin Andres Realpe  
**Programa:** Análisis y Desarrollo de Software  
**Tecnologías:** Python 3.12 · FastAPI · Scikit-learn · Pandas · Ollama (Llama 3.2) · OpenCV · YOLOv8 · React  

---

## Estructura del Proyecto

```text
Machine Learning/
├── docs/
│   └── investigacion.md                <- Respuestas teóricas (puntos 1-12, 29-42, 48-59), algoritmos e instrucciones
├── 01_ml_estres/                       <- Fase 2: ML con dataset real de estrés
│   ├── data/dataset_estres.csv         <- 300 registros reales (bajo, medio, alto)
│   ├── modelos/modelo_estres.pkl       <- Pipeline entrenado (StandardScaler + LogisticRegression)
│   ├── 01_entrenamiento_estres.py      <- Entrenamiento, evaluación y guardado con Pickle
│   ├── 02_predecir_estres.py           <- Carga con pickle.load() y predicción con nuevos datos
│   └── 03_comparacion_algoritmos.py    <- Comparación LogisticRegression vs DecisionTree vs RandomForest
├── 02_api_ml/                          <- Fase 3: API FastAPI para predicción de estrés
│   ├── main.py                         <- Endpoints GET /, GET /salud, POST /predecir
│   └── test_client.py                  <- Pruebas automatizadas con FastAPI TestClient
├── 03_api_reto/                        <- Fase 3 (Reto): Segunda API con dataset real UCI Student Performance
│   ├── data/student-por.csv            <- 649 registros reales (UCI ML Repository)
│   ├── modelos/modelo_academico.pkl    <- RandomForestClassifier entrenado
│   ├── entrenar_academico.py           <- Entrenamiento y evaluación
│   ├── main.py                         <- Endpoint POST /predecir
│   └── test_client.py                  <- Pruebas automatizadas
├── 04_ollama/                          <- Fase 4: Ollama y Llama 3.2 con FastAPI
│   ├── api_ollama_general/             <- Asistente general (POST /preguntar)
│   ├── reto_asistente_programacion/    <- Tutor especializado en Python (POST /orientar)
│   └── probar_asistentes.py            <- Prueba integrada de ambos asistentes
├── 05_yolo/                            <- Fase 5: Visión artificial con YOLOv8 y OpenCV
│   ├── yolov8n.pt                      <- Pesos preentrenados YOLOv8 Nano
│   ├── 01_yolo_camara.py               <- Práctica 1: cámara en tiempo real (salir con Q)
│   ├── 02_yolo_modelo_alternativo.py   <- Práctica 2: conteo de personas y aforo
│   ├── practica2_aplicacion.md         <- Explicación de clases, detección y uso
│   ├── api_yolo/                       <- Práctica 3: API FastAPI (POST /detectar y /detectar/imagen-anotada)
│   └── frontend_react/                 <- Reto: aplicación React + Vite con cámara web y canvas
├── 06_integrador/                      <- Fase 6: Proyecto integrador elegido (Opción B)
│   ├── main.py                         <- Asistente virtual de programación con sesiones e historial
│   ├── test_suite.py                   <- Suite de pruebas automáticas
│   ├── documentacion.md                <- Problemática, objetivo, arquitectura y pruebas
│   └── sustentacion_tecnica.md         <- Guion de sustentación y preguntas de código
├── evidencias/                         <- Salidas de consola, capturas reales en vivo y colección Postman
│   ├── postman_collection.json         <- Colección lista para importar en Postman
│   ├── 01_uvicorn_api_yolo_terminal.png
│   ├── 02_react_yolo_objetos_camara.jpg
│   ├── 03_react_yolo_multiple_camara.jpg
│   ├── 04_react_yolo_persona_camara.jpg
│   ├── fase2_ml_consola.txt
│   ├── fase3_apis_consola.txt
│   ├── fase4_ollama_consola.txt
│   ├── fase5_yolo_consola.txt
│   └── fase6_integrador_consola.txt
├── INFORME_TECNICO_Y_EVIDENCIAS.md     <- Informe consolidado final, dificultades y preguntas de sustentación
├── requirements.txt                    <- Dependencias Python 3.12 del entorno virtual común
└── .gitignore
```

---

## Instalación Desde Cero (Windows + Git Bash)

### 0. Clonar el repositorio desde GitHub
En **Git Bash**:
```bash
git clone https://github.com/AndresRealpe9/actividad-ml-ollama-yolo.git
cd actividad-ml-ollama-yolo
```

### 1. Crear y activar el entorno virtual común con Python 3.12
Dentro de la carpeta del proyecto (`actividad-ml-ollama-yolo`):
```bash
py -3.12 -m venv venv
source venv/Scripts/activate
python --version
```
*(Debe mostrar `Python 3.12.10`)*

### 2. Instalar las dependencias de Python
```bash
pip install -r requirements.txt
```

### 3. Verificar Ollama y el modelo Llama 3.2
```bash
ollama list
```
Si no aparece `llama3.2`, descárgalo con:
```bash
ollama pull llama3.2
```
Si el servidor local no está abierto, inícialo con:
```bash
ollama serve
```

### 4. Instalar dependencias del frontend React (Reto Fase 5)
```bash
cd 05_yolo/frontend_react
npm install
cd ../..
```

---

## Comandos para Ejecutar Cada Parte

*(Todos los comandos Python asumen `source venv/Scripts/activate` activo en Git Bash).*

### Fase 2 — Entrenamiento, predicción y comparación ML
```bash
python 01_ml_estres/01_entrenamiento_estres.py
python 01_ml_estres/02_predecir_estres.py
python 01_ml_estres/03_comparacion_algoritmos.py
```

### Fase 3 — APIs de Machine Learning con FastAPI
```bash
python 02_api_ml/test_client.py
uvicorn 02_api_ml.main:app --port 8000

python 03_api_reto/entrenar_academico.py
python 03_api_reto/test_client.py
uvicorn 03_api_reto.main:app --port 8001
```

### Fase 4 — Ollama y Llama 3.2
```bash
python 04_ollama/api_ollama_general/test_client.py
uvicorn 04_ollama.api_ollama_general.main:app --port 8002

python 04_ollama/reto_asistente_programacion/test_client.py
uvicorn 04_ollama.reto_asistente_programacion.main:app --port 8003

python 04_ollama/probar_asistentes.py
```

### Fase 5 — YOLO con cámara, FastAPI y React
```bash
python 05_yolo/01_yolo_camara.py
python 05_yolo/02_yolo_modelo_alternativo.py
python 05_yolo/api_yolo/test_client.py
uvicorn 05_yolo.api_yolo.main:app --port 8004
```
En una segunda terminal Git Bash para el frontend React:
```bash
cd 05_yolo/frontend_react
npm run dev
```

### Fase 6 — Proyecto Integrador (Opción B)
```bash
python 06_integrador/test_suite.py
uvicorn 06_integrador.main:app --port 8080
```

---

## Pasos Pendientes por el Aprendiz Antes de Entregar

1. **Pruebas en Postman:** importar [evidencias/postman_collection.json](file:///j:/Programacion/VisualStudio/Machine%20Learning/evidencias/postman_collection.json), ejecutar las peticiones con cada `uvicorn` levantado y guardar capturas de las respuestas en `evidencias/`.
2. **Pruebas físicas en ventana OpenCV y video corto:** ejecutar `05_yolo/01_yolo_camara.py` y `05_yolo/02_yolo_modelo_alternativo.py` (salir con `Q`) y grabar un video corto en `evidencias/` (la conexión en vivo de React con `uvicorn 05_yolo.api_yolo.main:app --port 8004` ya cuenta con capturas reales en `evidencias/01..04_*`).
3. **Dificultades personales:** completar tu espacio en [INFORME_TECNICO_Y_EVIDENCIAS.md](file:///j:/Programacion/VisualStudio/Machine%20Learning/INFORME_TECNICO_Y_EVIDENCIAS.md) si tuviste inconvenientes propios durante tus pruebas en cámara o Postman.
4. **Sustentación oral:** apoyarte en [06_integrador/sustentacion_tecnica.md](file:///j:/Programacion/VisualStudio/Machine%20Learning/06_integrador/sustentacion_tecnica.md) y la sección de preguntas de [INFORME_TECNICO_Y_EVIDENCIAS.md](file:///j:/Programacion/VisualStudio/Machine%20Learning/INFORME_TECNICO_Y_EVIDENCIAS.md).
