import os
import sys

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".yolo")
)

import cv2
from ultralytics import YOLO


class MonitorAforoPersonas:
    def __init__(self, limite_aforo: int = 5, modelo_path: str = None):
        if modelo_path is None:
            modelo_path = os.path.join(os.path.dirname(__file__), "yolov8n.pt")
        self.limite_aforo = limite_aforo
        self.modelo = YOLO(modelo_path)
        self.clase_persona_id = 0

    def procesar_fotograma(self, frame):
        resultados = self.modelo(frame, classes=[self.clase_persona_id], conf=0.40, verbose=False)
        r = resultados[0]
        conteo_personas = len(r.boxes)
        confianzas = []

        if conteo_personas <= self.limite_aforo:
            color_alerta = (0, 200, 0)
            mensaje_estado = "AFORO DENTRO DEL LIMITE PERMITIDO"
        else:
            color_alerta = (0, 0, 255)
            mensaje_estado = "ALERTA: AFORO MAXIMO EXCEDIDO"

        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            confianzas.append(round(conf * 100, 1))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_alerta, 2)
            cv2.putText(
                frame,
                f"Persona: {conf * 100:.0f}%",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color_alerta,
                2,
            )

        _, w, _ = frame.shape
        cv2.rectangle(frame, (0, 0), (w, 58), (30, 30, 30), -1)
        cv2.putText(
            frame,
            f"Personas detectadas: {conteo_personas} / Max: {self.limite_aforo}",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            mensaje_estado,
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color_alerta,
            2,
        )

        return frame, conteo_personas, confianzas


def ejecutar() -> None:
    monitor = MonitorAforoPersonas(limite_aforo=3)

    if len(sys.argv) > 1:
        ruta_img = sys.argv[1]
        frame = cv2.imread(ruta_img)
        if frame is None:
            print(f"[!] No se pudo leer la imagen: {ruta_img}")
            sys.exit(1)
        frame_anotado, conteo, confianzas = monitor.procesar_fotograma(frame)
        print(f"Imagen: {ruta_img}")
        print(f"Personas detectadas (clase 0 'person'): {conteo}")
        print(f"Confianzas (%): {confianzas}")
        print(f"Estado aforo (límite {monitor.limite_aforo}): {'EXCEDIDO' if conteo > monitor.limite_aforo else 'NORMAL'}")
        if len(sys.argv) > 2:
            cv2.imwrite(sys.argv[2], frame_anotado)
            print(f"Resultado guardado en: {sys.argv[2]}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] No se detectó cámara en el índice 0.")
        sys.exit(1)

    print("Monitor de aforo activo. Presione 'Q' para salir.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_anotado, _, _ = monitor.procesar_fotograma(frame)
        cv2.imshow("Monitor de Aforo - YOLOv8", frame_anotado)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ejecutar()
