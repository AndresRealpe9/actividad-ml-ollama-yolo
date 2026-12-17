# Documento de Investigación: Machine Learning, Ollama y Visión Artificial con YOLO

| Campo | Detalle |
| :--- | :--- |
| **Programa de formación:** | Análisis y Desarrollo de Software |
| **Aprendiz:** | Edwin Andres Realpe |
| **Fecha:** | 16 de diciembre de 2026 |
| **Tecnologías:** | Python 3.12 · FastAPI · Scikit-learn · Pandas · Ollama (Llama 3.2) · OpenCV · YOLOv8 |

---

## 1. Investigación sobre Machine Learning (Puntos 1 al 12)

### 1. ¿Qué es Machine Learning?
El **Machine Learning** (aprendizaje automático) es una rama de la inteligencia artificial que permite a un programa aprender patrones directamente a partir de datos reales, en lugar de seguir reglas escritas paso a paso por un programador. Con suficientes ejemplos, el sistema aprende qué características se relacionan con un resultado y puede hacer predicciones sobre datos nuevos.

### 2. ¿Qué es inteligencia artificial?
La **inteligencia artificial (IA)** es el área de la informática dedicada a crear sistemas capaces de realizar tareas que normalmente requieren inteligencia humana, como entender lenguaje, reconocer imágenes, responder preguntas, tomar decisiones o resolver problemas.

### 3. ¿Qué diferencias existen entre inteligencia artificial y Machine Learning?
* **Alcance:** La inteligencia artificial es el campo general (incluye sistemas basados en reglas fijas, lógica, robótica y aprendizaje); el Machine Learning es una parte específica dentro de la IA.
* **Cómo resuelven el problema:** Una IA tradicional puede funcionar con reglas escritas a mano (`if/else`), mientras que el Machine Learning **aprende esas reglas automáticamente desde los datos**.
* **Dependencia de datos:** Un sistema clásico de reglas no necesita ejemplos históricos para funcionar; un modelo de Machine Learning sí necesita un conjunto de datos para entrenarse y mejorar.

### 4. ¿Qué es el aprendizaje supervisado?
Es un tipo de aprendizaje donde el modelo entrena usando datos que **ya tienen la respuesta correcta** (etiquetas). Por ejemplo, si le damos registros con horas de sueño, horas de trabajo y cansancio junto con la etiqueta real de estrés (`bajo`, `medio` o `alto`), el modelo aprende a relacionar esos valores para predecir el nivel de estrés en casos nuevos.

### 5. ¿Qué es el aprendizaje no supervisado?
Es un tipo de aprendizaje donde los datos **no tienen respuestas ni etiquetas previas**. El algoritmo explora los datos por su cuenta para descubrir grupos similares, patrones escondidos o comportamientos raros (por ejemplo, agrupar usuarios con hábitos parecidos sin haberles asignado una categoría antes).

### 6. ¿Qué es el aprendizaje por refuerzo?
Es un tipo de aprendizaje donde un programa (llamado **agente**) aprende mediante **prueba y error** dentro de un entorno. Cuando toma una buena decisión recibe una **recompensa**, y cuando falla recibe una penalización. Repite este proceso muchas veces hasta aprender la estrategia que obtiene la mayor recompensa posible (por ejemplo, un bot que aprende a jugar ajedrez o un robot que aprende a caminar).

### 7. ¿Qué es un dataset?
Un **dataset** es una tabla o colección organizada de datos que se usa para entrenar y probar modelos. Cada fila representa un caso o registro (por ejemplo, una persona), y cada columna representa un dato o característica medida. En este proyecto usamos el archivo `01_ml_estres/data/dataset_estres.csv` con 300 registros reales de clase.

### 8. ¿Qué son las variables predictoras?
Son las columnas de entrada (conocidas como **`X`** o *features*) que el modelo analiza para hacer una predicción. En el dataset de estrés trabajado en clase, las 4 variables predictoras son:
* `horas_sueno`
* `horas_trabajo`
* `actividad_fisica`
* `nivel_cansancio`

### 9. ¿Qué es una variable objetivo?
Es la columna de salida (conocida como **`y`** o *target*) que queremos que el modelo aprenda a predecir. En nuestro dataset de estrés, la variable objetivo es `nivel_estres`, que toma tres posibles valores: `bajo`, `medio` o `alto`.

### 10. ¿Qué es el entrenamiento de un modelo?
Es el proceso en el que el algoritmo recibe los datos de entrenamiento (`X_train` y `y_train`) y ajusta sus cálculos internos (pesos o reglas de decisión) para cometer la menor cantidad de errores posible al intentar acertar la variable objetivo.

### 11. ¿Qué es una predicción?
Es el resultado que entrega un modelo ya entrenado cuando le enviamos datos nuevos que no había visto antes. Por ejemplo, al pasarle las horas de sueño, trabajo, actividad física y cansancio de una persona nueva, el modelo estima si su nivel de estrés será `bajo`, `medio` o `alto`.

### 12. ¿Qué diferencia existe entre clasificación y regresión?

| Aspecto | Clasificación | Regresión |
| :--- | :--- | :--- |
| **¿Qué predice?** | Una **categoría o etiqueta** (valores discretos). | Un **número continuo** (cantidad o medida). |
| **Pregunta típica** | "¿A qué grupo pertenece?" | "¿Cuánto vale o cuánto mide?" |
| **Métricas comunes** | *Accuracy* (exactitud), precisión, *recall*, *F1-score*. | Error cuadrático medio (MSE/RMSE), error absoluto medio (MAE), $R^2$. |
| **Ejemplo** | Predecir si el estrés es `bajo`, `medio` o `alto`, o si un correo es spam o no. | Predecir el precio exacto de una casa o el consumo de energía en kWh. |

---

## 2. Algoritmos de Machine Learning

### 1. Regresión logística
* **Cómo funciona:** Aunque su nombre dice "regresión", se usa para **clasificación**. Calcula una combinación matemática de las variables de entrada y la transforma en una probabilidad entre 0 y 1 (para dos clases con la función sigmoide, o entre varias clases con *softmax*). Luego elige la categoría con mayor probabilidad.
* **Ejemplo de aplicación:** Predecir el nivel de estrés de una persona (`bajo`, `medio`, `alto`) o detectar si un cliente pagará o no un crédito bancario según sus ingresos e historial.

### 2. Regresión lineal
* **Cómo funciona:** Es un algoritmo de **regresión** que busca trazar la mejor línea recta (o plano cuando hay varias variables) que pase lo más cerca posible de todos los puntos de datos, reduciendo al mínimo la distancia entre los valores reales y los predichos.
* **Ejemplo de aplicación:** Estimar el precio de una vivienda en función de sus metros cuadrados, número de habitaciones y antigüedad.

### 3. Árboles de decisión
* **Cómo funciona:** Toma decisiones haciendo una cadena de preguntas simples de "sí o no" sobre las variables, formando una estructura parecida a un árbol invertido (por ejemplo: *¿horas_sueno <= 5.5?* -> si es sí, evalúa *¿nivel_cansancio > 7.0?*). En cada paso elige la pregunta que separa mejor las clases.
* **Ejemplo de aplicación:** Clasificar solicitudes de soporte técnico o evaluar el riesgo inicial de un paciente en urgencias según fiebre, presión y síntomas.

### 4. Random Forest
* **Cómo funciona:** Crea muchos árboles de decisión distintos (un "bosque"), entrenando cada árbol con muestras aleatorias de los datos y de las variables. Al predecir, todos los árboles votan y gana la categoría elegida por la mayoría (o el promedio en regresión). Esto reduce errores y evita que el modelo "memorice" demasiado un único árbol (*overfitting*).
* **Ejemplo de aplicación:** Detectar transacciones bancarias fraudulentas analizando monto, horario, país y frecuencia de uso de la tarjeta.

### 5. K-Nearest Neighbors (KNN)
* **Cómo funciona:** No construye una fórmula complicada durante el entrenamiento; simplemente guarda los ejemplos. Cuando llega un dato nuevo, mide qué tan cerca está de los datos guardados (por ejemplo usando distancia euclidiana), busca los **$K$ vecinos más cercanos** y asigna la etiqueta más común entre ellos.
* **Ejemplo de aplicación:** Recomendar productos o películas a un usuario buscando a los $K$ usuarios con gustos más parecidos.

### 6. K-Means
* **Cómo funciona:** Es un algoritmo **no supervisado** para agrupar datos (*clustering*). El usuario indica cuántos grupos ($K$) desea formar; el algoritmo coloca $K$ puntos centrales (centroides), asigna cada registro al centroide más cercano y recalcula el centro de cada grupo varias veces hasta que los grupos dejan de cambiar.
* **Ejemplo de aplicación:** Segmentar clientes de una tienda virtual según su frecuencia de compra y gasto promedio para diseñar campañas distintas para cada grupo.

---

## 3. Explicación de Instrucciones con Líneas Reales de Mi Código

Las siguientes instrucciones pertenecen al código del proyecto en [01_ml_estres/01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py) y [01_ml_estres/02_predecir_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/02_predecir_estres.py):

1. **`pd.read_csv()`** — Línea 16 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L16):
   ```python
   df = pd.read_csv(dataset_path)
   ```
   Lee el archivo CSV de estrés desde el disco y lo carga en una tabla de Pandas llamada `DataFrame` (`df`) para poder revisar columnas, filtrar datos y pasárselos al modelo.

2. **`df.drop()`** — Línea 28 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L28):
   ```python
   X = df.drop(columns=["nivel_estres"])
   ```
   Quita la columna objetivo `"nivel_estres"` de la tabla para quedarse únicamente con las columnas predictoras en `X`, evitando así que el modelo vea la respuesta durante el entrenamiento.

3. **`train_test_split()`** — Líneas 39-41 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L39-L41):
   ```python
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.20, random_state=42, stratify=y
   )
   ```
   Divide los datos en dos partes: 80 % para entrenar (`X_train`, `y_train`) y 20 % para probar (`X_test`, `y_test`). `random_state=42` fija la aleatoriedad para obtener siempre la misma división, y `stratify=y` mantiene la proporción de clases en ambas partes.

4. **`LogisticRegression()`** — Líneas 51-55 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L51-L55):
   ```python
   clasificador = LogisticRegression(max_iter=1000, random_state=42)
   modelo = Pipeline([
       ("escalador", StandardScaler()),
       ("clasificador", clasificador),
   ])
   ```
   Crea el objeto del modelo de regresión logística (aún sin entrenar) con hasta 1000 iteraciones y lo encapsula en un `Pipeline` junto a `StandardScaler()` para que el escalado se ajuste solo sobre los datos de entrenamiento.

5. **`model.fit()`** — Línea 57 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L57):
   ```python
   modelo.fit(X_train, y_train)
   ```
   Entrena el escalador y el modelo usando únicamente los datos de entrenamiento (`X_train`, `y_train`) para que aprenda la relación entre hábitos y nivel de estrés.

6. **`model.predict()`** — Línea 64 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L64):
   ```python
   y_pred = modelo.predict(X_test)
   ```
   Usa el modelo ya entrenado para predecir la etiqueta de estrés (`bajo`, `medio` o `alto`) sobre los datos de prueba (`X_test`), que el modelo nunca vio durante el entrenamiento.

7. **`accuracy_score()`** — Línea 66 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L66):
   ```python
   acc = accuracy_score(y_test, y_pred)
   ```
   Compara las etiquetas reales (`y_test`) con las predichas (`y_pred`) y calcula qué porcentaje total de aciertos obtuvo el modelo.

8. **`classification_report()`** — Línea 74 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L74):
   ```python
   print(classification_report(y_test, y_pred, labels=etiquetas, zero_division=0))
   ```
   Muestra un reporte detallado por cada clase (`bajo`, `medio`, `alto`) con las métricas *precision*, *recall*, *f1-score* y *support*.

9. **`pickle.dump()`** — Líneas 83-84 de [01_entrenamiento_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/01_entrenamiento_estres.py#L83-L84):
   ```python
   with open(modelo_path, "wb") as f:
       pickle.dump(modelo, f)
   ```
   Serializa el `Pipeline` entrenado y lo guarda en un archivo binario `.pkl` (`"wb"` = escritura binaria) para reutilizarlo después sin volver a entrenarlo.

10. **`pickle.load()`** — Líneas 13-14 de [02_predecir_estres.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/01_ml_estres/02_predecir_estres.py#L13-L14):
    ```python
    with open(modelo_path, "rb") as f:
        modelo = pickle.load(f)
    ```
    Abre el archivo `.pkl` en modo lectura binaria (`"rb"`) desde otro script o desde la API FastAPI y reconstruye el modelo en memoria listo para hacer predicciones.

---

## 4. Inteligencia Artificial Local con Ollama y Llama 3.2 (Puntos 29 al 42)

### 29. ¿Qué es Ollama?
**Ollama** es una herramienta gratuita que permite descargar, administrar y ejecutar modelos de lenguaje en nuestro propio computador. Funciona como un servidor local (por defecto en `http://127.0.0.1:11434`) al que se le pueden enviar preguntas por consola o mediante peticiones HTTP desde Python.

### 30. ¿Qué es Llama 3.2?
**Llama 3.2** es una familia de modelos de lenguaje creada por Meta, pensada para ser ligera y correr con fluidez en computadores personales y portátiles (incluyendo versiones compactas de texto de **1B** y **3B** de parámetros).

### 31. ¿Qué es un modelo de lenguaje grande (LLM)?
Un **LLM (*Large Language Model*)** es una red neuronal entrenada con enormes cantidades de texto para comprender instrucciones y generar respuestas coherentes en lenguaje natural o código de programación, prediciendo palabra por palabra (tokens) según el contexto de la conversación.

### 32. ¿Qué significa ejecutar un modelo localmente?
Significa que todo el procesamiento ocurre **dentro de nuestro propio computador** (usando nuestra RAM, CPU o tarjeta gráfica), sin enviar los textos ni depender de servidores externos en la nube.

### 33. ¿Qué ventajas tiene utilizar modelos locales?
* **Privacidad:** Los datos, preguntas y fragmentos de código nunca salen de nuestra máquina.
* **Cero costos por uso:** No se paga por token ni por suscripción mensual.
* **Funciona sin Internet:** Una vez descargado el modelo, responde incluso sin conexión a la red.
* **Control:** Podemos configurar el modelo, la temperatura y las instrucciones de sistema a nuestra medida.

### 34. ¿Qué requisitos de hardware se deben considerar?
* **Procesador (CPU):** Procesador moderno de 4 núcleos o más (Intel Core i5 / AMD Ryzen 5 en adelante).
* **Memoria RAM:** Mínimo 8 GB de RAM para modelos livianos como `llama3.2:1b` (1.3 GB en disco); 16 GB recomendados para `llama3.2:3b` y trabajo fluido junto al editor y navegador.
* **GPU (opcional pero recomendable):** Tarjeta gráfica NVIDIA con 4 GB a 8 GB de VRAM acelera mucho el tiempo de respuesta; si no hay GPU dedicada, Ollama corre sobre la CPU (más lento, pero funcional).
* **Almacenamiento:** Disco SSD con espacio libre suficiente (al menos 5–10 GB).

### 35. ¿Qué es un prompt?
Es el texto de entrada o instrucción que le enviamos al modelo para pedirle algo (una pregunta, un problema de programación o una orden sobre cómo debe responder).

### 36. ¿Qué función cumple el parámetro `messages`?
En la ruta `/api/chat` de Ollama, `messages` es la lista de mensajes de la conversación. Permite enviar las instrucciones del sistema, la pregunta actual y, si se desea, el historial previo para que el modelo entienda el contexto. En [04_ollama/api_ollama_general/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/04_ollama/api_ollama_general/main.py#L62-L67) se define así:
```python
"messages": [
    {
        "role": "user",
        "content": payload.pregunta,
    }
]
```

### 37. ¿Qué significa el rol `user`?
Indica que el contenido de ese mensaje proviene del **usuario humano** que hace la pregunta. Se diferencia del rol `system` (instrucciones fijas de comportamiento del asistente) y del rol `assistant` (respuestas anteriores generadas por el modelo).

### 38. ¿Qué función cumple `requests.post()`?
Es la función de la librería `requests` en Python que envía una petición HTTP de tipo **POST** hacia una URL (en nuestro caso, hacia Ollama local) adjuntando los datos del prompt. En [04_ollama/api_ollama_general/main.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/04_ollama/api_ollama_general/main.py#L76):
```python
resp = requests.post(OLLAMA_URL, json=cuerpo_ollama, timeout=OLLAMA_TIMEOUT)
```

### 39. ¿Qué significa enviar información en formato JSON?
JSON (*JavaScript Object Notation*) es un formato de texto ligero en pares clave-valor que entienden casi todos los lenguajes y APIs. Al usar `json=cuerpo_ollama` en `requests.post()`, Python convierte el diccionario en texto JSON válido y agrega automáticamente la cabecera `Content-Type: application/json`.

### 40. ¿Qué hace `response.json()`?
Toma la respuesta en texto JSON que devolvió el servidor (en nuestro código `resp.json()`, línea 84) y la convierte en un diccionario de Python para leer fácilmente los campos, por ejemplo `data.get("message", {}).get("content")`.

### 41. ¿Qué diferencia existe entre `stream=True` y `stream=False`?

| Parámetro | Comportamiento | Cuándo conviene |
| :--- | :--- | :--- |
| **`stream=True`** | Ollama va enviando la respuesta por pedazos (token a token) a medida que la genera. | En chats interactivos donde se quiere ver escribir al modelo en tiempo real. |
| **`stream=False`** | Ollama espera a terminar toda la respuesta y la devuelve en un solo objeto JSON completo. | En APIs REST simples con FastAPI, porque facilita leer la respuesta completa con `resp.json()`. |

### 42. ¿Qué función cumple el parámetro `timeout`?
Define el tiempo máximo en segundos que Python esperará la respuesta del servidor antes de cancelar la espera y lanzar una excepción `requests.exceptions.Timeout` (en nuestro código `OLLAMA_TIMEOUT`, con valor por defecto `180`). Así evitamos que la API se quede congelada indefinidamente si Ollama tarda demasiado o se bloquea.

---

## 5. Visión Artificial con YOLO y Cámara (Puntos 48 al 59)

### 48. ¿Qué es visión artificial?
La **visión artificial** (o visión por computador) es el área de la IA que permite a una computadora analizar e interpretar imágenes o videos para identificar qué objetos aparecen, dónde están y tomar decisiones a partir de lo que "ve".

### 49. ¿Qué es YOLO?
**YOLO** (*You Only Look Once*, "solo miras una vez") es una familia de modelos de detección de objetos muy rápida y precisa. Se llama así porque analiza toda la imagen en una sola pasada de la red neuronal para localizar y clasificar varios objetos al mismo tiempo, lo que permite usarlo en video en tiempo real.

### 50. ¿Qué significa detección de objetos?
Es la tarea de encontrar **qué** objetos aparecen dentro de una imagen o video y **dónde** se ubican exactamente, encerrando cada uno en un recuadro (*bounding box*) con su nombre y su porcentaje de confianza.

### 51. ¿Qué es OpenCV?
**OpenCV** (*Open Source Computer Vision Library*) es la librería libre más usada en Python para trabajar con imágenes y video. Con ella activamos la cámara web (`cv2.VideoCapture`), leemos fotogramas, dibujamos rectángulos y textos sobre la imagen y mostramos la ventana en pantalla.

### 52. ¿Qué es una imagen digital?
Es una imagen representada como una cuadrícula (matriz) de pequeños puntos llamados **píxeles**. En una imagen a color cada píxel guarda tres valores numéricos (entre 0 y 255) correspondientes a los canales de color; en OpenCV el orden estándar es **BGR** (Azul, Verde, Rojo).

### 53. ¿Qué es un fotograma o frame?
Un **fotograma** (*frame*) es cada imagen individual que compone un video. Cuando una cámara captura 30 fotogramas por segundo (30 FPS) y se muestran uno tras otro, percibimos movimiento continuo. OpenCV y YOLO procesan el video fotograma por fotograma.

### 54. ¿Qué es una cámara IP?
Es una cámara de video que se conecta a una red (cable o Wi-Fi) mediante el protocolo IP y transmite el video en tiempo real usando direcciones de red (por ejemplo mediante protocolo RTSP o HTTP), a diferencia de una webcam conectada por USB.

### 55. ¿Qué es un modelo preentrenado?
Es un modelo que ya fue entrenado previamente con miles o millones de imágenes por sus autores (por ejemplo `yolov8n.pt` entrenado sobre el dataset COCO). Podemos descargarlo y usarlo directamente para detectar 80 tipos de objetos comunes sin tener que entrenarlo desde cero.

### 56. ¿Qué es un dataset de imágenes?
Es una colección organizada de fotografías junto con sus anotaciones (qué objeto aparece en cada foto y las coordenadas de su recuadro), usada para entrenar o evaluar modelos de visión artificial (por ejemplo el dataset COCO o datasets especializados de señales o cascos).

### 57. ¿Qué es una etiqueta o clase?
Es el nombre o categoría que identifica a cada tipo de objeto que el modelo sabe reconocer, como `person` (persona), `car` (carro), `cell phone` (celular) o `chair` (silla).

### 58. ¿Qué significa nivel de confianza en una detección?
Es un número entre `0.0` y `1.0` (o de `0 %` a `100 %`) que indica qué tan seguro está el modelo de que el objeto dentro del recuadro corresponde realmente a esa etiqueta. Normalmente se define un umbral mínimo (por ejemplo `conf=0.45`) para ocultar detecciones dudosas.

### 59. ¿Qué diferencia existe entre clasificación de imágenes y detección de objetos?

| Aspecto | Clasificación de imágenes | Detección de objetos |
| :--- | :--- | :--- |
| **¿Qué entrega?** | Una sola categoría general para toda la foto (ej. "es un perro"). | Todos los objetos encontrados, su categoría y la posición exacta de cada uno. |
| **Recuadros (*Bounding Boxes*)** | No dibuja recuadros ni indica ubicación. | Sí entrega coordenadas `[x1, y1, x2, y2]` para cada objeto. |
| **Varios objetos a la vez** | No indica cuántos objetos hay ni dónde están. | Detecta, ubica y permite contar múltiples objetos en la misma imagen. |

---

## 6. Fuentes Consultadas

* **Google Developers — Machine Learning Crash Course (Paradigmas de aprendizaje):** https://developers.google.com/machine-learning/crash-course
* **Scikit-learn — User Guide: Supervised Learning:** https://scikit-learn.org/stable/supervised_learning.html
* **Scikit-learn — User Guide: Unsupervised Learning:** https://scikit-learn.org/stable/unsupervised_learning.html
* **Scikit-learn — `LogisticRegression` API Reference:** https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
* **Scikit-learn — `RandomForestClassifier` y Ensembles:** https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
* **Scikit-learn — Getting Started (`fit`, `predict`):** https://scikit-learn.org/stable/getting_started.html
* **Pandas — `pandas.read_csv` Documentation:** https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
* **Pandas — `pandas.DataFrame.drop` Documentation:** https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.drop.html
* **Python Standard Library — `pickle` (Object Serialization):** https://docs.python.org/3/library/pickle.html
* **Python Requests — Quickstart Guide (`requests.post`, `response.json`):** https://requests.readthedocs.io/en/latest/user/quickstart/
* **FastAPI — Official Documentation & Request Body:** https://fastapi.tiangolo.com/tutorial/body/
* **Pydantic — Official Documentation:** https://docs.pydantic.dev/
* **Ollama — Official API Documentation (`POST /api/chat`):** https://github.com/ollama/ollama/blob/main/docs/api.md y https://docs.ollama.com/api
* **Ultralytics — YOLO Documentation & Predict Mode:** https://docs.ultralytics.com y https://docs.ultralytics.com/modes/predict/
* **OpenCV — Python Tutorials Documentation:** https://docs.opencv.org/master/d6/d00/tutorial_py_root.html
