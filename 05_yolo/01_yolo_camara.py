import os
import sys
import time

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".yolo")
)

import cv2
from ultralytics import YOLO


def detectar_y_dibujar(modelo: YOLO, frame, conf_minima: float = 0.45):
    resultados = modelo(frame, conf=conf_minima, verbose=False)
    r = resultados[0]
    detecciones = []

    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        nombre_clase = modelo.names[cls_id]
        detecciones.append((nombre_clase, conf, (x1, y1, x2, y2)))

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        etiqueta = f"{nombre_clase}: {conf * 100:.1f}%"
        (w, _), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + w + 6, y1), (0, 255, 0), -1)
        cv2.putText(
            frame,
            etiqueta,
            (x1 + 3, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return frame, detecciones


def iniciar_deteccion_camara() -> None:
    ruta_pesos = os.path.join(os.path.dirname(__file__), "yolov8n.pt")
    modelo = YOLO(ruta_pesos)

    if len(sys.argv) > 1:
        ruta_img = sys.argv[1]
        frame = cv2.imread(ruta_img)
        if frame is None:
            print(f"[!] No se pudo leer la imagen: {ruta_img}")
            sys.exit(1)
        frame_anotado, detecciones = detectar_y_dibujar(modelo, frame)
        print(f"Imagen procesada: {ruta_img} | Objetos detectados: {len(detecciones)}")
        for nombre, conf, coords in detecciones:
            print(f" - {nombre}: {conf * 100:.1f}% | bbox={coords}")
        if len(sys.argv) > 2:
            cv2.imwrite(sys.argv[2], frame_anotado)
            print(f"Imagen anotada guardada en: {sys.argv[2]}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] No se pudo activar la cámara en el índice 0.")
        print("Verifique que la cámara esté conectada y disponible.")
        sys.exit(1)

    print("Cámara activada. Presione la tecla 'Q' para salir.")
    contador_frames = 0
    fps_inicio = time.time()
    fps_actual = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] No se pudo leer el fotograma de la cámara.")
            break

        contador_frames += 1
        frame, detecciones = detectar_y_dibujar(modelo, frame, conf_minima=0.45)

        if contador_frames % 10 == 0:
            transcurrido = time.time() - fps_inicio
            fps_actual = 10.0 / transcurrido if transcurrido > 0 else 0.0
            fps_inicio = time.time()

        cv2.putText(
            frame,
            f"FPS: {fps_actual:.1f} | Objetos: {len(detecciones)} | Salir: Q",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Deteccion en Tiempo Real - YOLOv8", frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    iniciar_deteccion_camara()
