import { useEffect, useRef, useState } from "react";

const API_URL = "http://127.0.0.1:8004/detectar?conf_minima=0.40";

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const busyRef = useRef(false);

  const [activo, setActivo] = useState(false);
  const [estado, setEstado] = useState("Inactivo");
  const [error, setError] = useState("");
  const [latenciaMs, setLatenciaMs] = useState(0);
  const [totalObjetos, setTotalObjetos] = useState(0);
  const [detecciones, setDetecciones] = useState([]);
  const [resumen, setResumen] = useState({});

  const limpiarCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  };

  const dibujarDetecciones = (lista) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    lista.forEach((det) => {
      const { x1, y1, x2, y2 } = det.bbox;
      const ancho = x2 - x1;
      const alto = y2 - y1;

      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 3;
      ctx.strokeRect(x1, y1, ancho, alto);

      const etiqueta = `${det.objeto} (${det.porcentaje_confianza})`;
      ctx.font = "bold 14px sans-serif";
      const anchoTexto = ctx.measureText(etiqueta).width;

      ctx.fillStyle = "#10b981";
      ctx.fillRect(x1, Math.max(0, y1 - 22), anchoTexto + 12, 22);

      ctx.fillStyle = "#000000";
      ctx.fillText(etiqueta, x1 + 6, Math.max(16, y1 - 6));
    });
  };

  const enviarFotograma = () => {
    const video = videoRef.current;
    if (!video || video.readyState !== 4 || busyRef.current) return;

    busyRef.current = true;
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = video.videoWidth;
    tempCanvas.height = video.videoHeight;
    const tempCtx = tempCanvas.getContext("2d");
    tempCtx.drawImage(video, 0, 0);

    tempCanvas.toBlob(
      async (blob) => {
        if (!blob) {
          busyRef.current = false;
          return;
        }
        const formData = new FormData();
        formData.append("archivo", blob, "frame.jpg");
        const inicio = performance.now();

        try {
          const resp = await fetch(API_URL, {
            method: "POST",
            body: formData,
          });
          if (!resp.ok) {
            throw new Error(`HTTP ${resp.status}`);
          }
          const data = await resp.json();
          const fin = performance.now();

          setLatenciaMs(Math.round(fin - inicio));
          setTotalObjetos(data.total_objetos || 0);
          setDetecciones(data.detecciones || []);
          setResumen(data.resumen_por_clase || {});
          dibujarDetecciones(data.detecciones || []);
          setError("");
        } catch (err) {
          setError(`No se pudo conectar con el backend YOLO: ${err.message}`);
        } finally {
          busyRef.current = false;
        }
      },
      "image/jpeg",
      0.75
    );
  };

  const iniciarCamara = async () => {
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setActivo(true);
      setEstado("Transmitiendo");
      timerRef.current = setInterval(enviarFotograma, 400);
    } catch (err) {
      setError(`No se pudo acceder a la cámara del navegador: ${err.message}`);
    }
  };

  const detenerCamara = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setActivo(false);
    setEstado("Detenido");
    setTotalObjetos(0);
    setDetecciones([]);
    setResumen({});
    limpiarCanvas();
  };

  useEffect(() => {
    return () => {
      detenerCamara();
    };
  }, []);

  return (
    <div className="contenedor">
      <header className="cabecera">
        <h1>Detección en Tiempo Real con React + FastAPI + YOLOv8</h1>
        <p>Captura fotogramas desde el navegador y visualiza las detecciones devueltas por Python</p>
      </header>

      <div className="grid">
        <div className="tarjeta-video">
          <div className="marco-camara">
            <video ref={videoRef} autoPlay playsInline muted />
            <canvas ref={canvasRef} />
          </div>
          <div className="controles">
            <button onClick={iniciarCamara} disabled={activo}>
              Iniciar cámara
            </button>
            <button className="secundario" onClick={detenerCamara} disabled={!activo}>
              Detener
            </button>
          </div>
          {error && <p className="mensaje-error">{error}</p>}
        </div>

        <aside className="panel">
          <h2>Métricas en vivo</h2>
          <div className="metrica">
            <span>Estado</span>
            <strong>{estado}</strong>
          </div>
          <div className="metrica">
            <span>Latencia</span>
            <strong>{latenciaMs} ms</strong>
          </div>
          <div className="metrica">
            <span>Total objetos</span>
            <strong>{totalObjetos}</strong>
          </div>

          <h2>Resumen por clase</h2>
          <div className="lista">
            {Object.keys(resumen).length === 0 ? (
              <p className="vacio">Sin detecciones aún.</p>
            ) : (
              Object.entries(resumen).map(([clase, cantidad]) => (
                <div className="item" key={clase}>
                  <span>{clase}</span>
                  <strong>{cantidad}</strong>
                </div>
              ))
            )}
          </div>

          <h2>Detalle</h2>
          <div className="lista">
            {detecciones.map((d, idx) => (
              <div className="item" key={`${d.objeto}-${idx}`}>
                <span>{d.objeto}</span>
                <strong>{d.porcentaje_confianza}</strong>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </div>
  );
}

export default App;
