# Práctica 2 (Ejercicio 5): Sistema de Detección y Conteo de Personas

## 1. Aplicación Seleccionada
Se implementó un **sistema de detección y conteo de personas para control de aforo** en [02_yolo_modelo_alternativo.py](file:///j:/Programacion/VisualStudio/Machine%20Learning/05_yolo/02_yolo_modelo_alternativo.py).

## 2. Qué Detecta y Qué Clases Reconoce
* **Modelo utilizado:** `yolov8n.pt` (YOLOv8 Nano preentrenado sobre el dataset **Microsoft COCO**).
* **Clases totales que conoce el modelo:** Las **80 clases** del dataset COCO (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `backpack`, `chair`, `laptop`, `cell phone`, etc.).
* **Clase aplicada en esta práctica:** Se filtra exclusivamente la clase **`0: person`** mediante el parámetro `classes=[0]` con umbral de confianza `conf=0.40`. Esto ignora objetos de fondo (sillas, autos, bolsos) y cuenta únicamente cuántas personas hay en la escena.

## 3. Cómo se Utiliza
1. **Con cámara web en tiempo real:**
   ```bash
   source venv/Scripts/activate
   python 05_yolo/02_yolo_modelo_alternativo.py
   ```
   Muestra cada persona dentro de un recuadro verde (si el conteo está dentro del límite de aforo) o rojo (si supera el límite) y se detiene al presionar **`Q`**.
2. **Sobre una fotografía de prueba:**
   ```bash
   python 05_yolo/02_yolo_modelo_alternativo.py ruta_imagen.jpg ruta_salida.jpg
   ```
