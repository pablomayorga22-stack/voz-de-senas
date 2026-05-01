from flask import Flask, render_template, Response, jsonify # flask para el servidor web
import cv2 # opencv para capturar la camara
import mediapipe as mp # mediapipe para detectar cuerpo y manos
import numpy as np # numpy para operaciones numericas
import joblib # para cargar los modelos entrenados
from collections import Counter # para suavizar predicciones con historial
from mediapipe.tasks.python import vision # modulo de vision de mediapipe
from mediapipe.tasks.python import BaseOptions # configuracion base de mediapipe
import threading # para manejar la camara en un hilo separado sin bloquear el servidor

# ============================================================
# INICIALIZAR FLASK
# ============================================================
app = Flask(__name__) # crear la aplicacion web

# ============================================================
# CARGAR MODELOS ENTRENADOS
# ============================================================
try:
    model = joblib.load("model.pkl") # modelo de señas
    print(f"[OK] Modelo de señas: {sorted(model.classes_.tolist())}")
except FileNotFoundError:
    print("[ERROR] No se encontro model.pkl")
    model = None

try:
    modelo_emociones = joblib.load("modelo_emociones.pkl") # modelo de emociones
    print(f"[OK] Modelo de emociones: {sorted(modelo_emociones.classes_.tolist())}")
except FileNotFoundError:
    print("[ERROR] No se encontro modelo_emociones.pkl")
    modelo_emociones = None

# ============================================================
# CONFIGURACION DE MEDIAPIPE
# ============================================================
pose_options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="pose_landmarker_full.task"),
    running_mode=vision.RunningMode.VIDEO
)
pose_detector = vision.PoseLandmarker.create_from_options(pose_options)

hand_options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2,
    running_mode=vision.RunningMode.VIDEO
)
hand_detector = vision.HandLandmarker.create_from_options(hand_options)

# ============================================================
# PARAMETROS DE PREDICCION
# ============================================================
SEQUENCE_LENGTH = 60 # frames por muestra, igual que en entrenar.py
CONFIDENCE_SENAS = 0.65 # umbral de confianza para mostrar seña
CONFIDENCE_EMOCIONES = 0.50 # umbral para emociones
HISTORIAL_SIZE = 5 # predicciones recientes para suavizar
THRESHOLD_MOVIMIENTO = 0.005 # sensibilidad de deteccion de movimiento
SIN_MOVIMIENTO_FRAMES = 3 # frames quieto antes de predecir

# ============================================================
# NORMALIZACION - identica a entrenar.py (CRITICO)
# ============================================================
def normalize(data):
    data = np.array(data)
    data = data - np.mean(data)
    data = data / (np.std(data) + 1e-6)
    return data

# ============================================================
# VARIABLES GLOBALES DE ESTADO (compartidas entre hilos)
# ============================================================
estado = {
    "texto_sena": "Esperando seña...", # traduccion actual
    "emocion": "", # emocion detectada
    "confianza": 0.0 # confianza de la prediccion
}
estado_lock = threading.Lock() # lock para acceso seguro entre hilos

sequence = [] # buffer de frames de señas
sequence_face = [] # buffer de frames de cara
prev_frame_data = None # frame anterior para calcular movimiento
quiet_counter = 0 # frames sin movimiento
moviendo = False # bandera de movimiento
historial_senas = [] # historial de predicciones
global_timestamp = 0 # timestamp para mediapipe

# ============================================================
# CAPTURA Y PROCESAMIENTO DE VIDEO
# ============================================================
camera = cv2.VideoCapture(0) # abrir camara principal

def procesar_frame(frame):
    """Procesa cada frame: detecta, predice y actualiza estado global"""
    global sequence, sequence_face, prev_frame_data, quiet_counter
    global moviendo, historial_senas, global_timestamp

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # convertir a RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = pose_detector.detect_for_video(mp_image, global_timestamp) # detectar cuerpo
    hand_result = hand_detector.detect_for_video(mp_image, global_timestamp) # detectar manos
    global_timestamp += 1

    if not result.pose_landmarks:
        return frame # si no detecta cuerpo, retornar frame sin cambios

    # --- extraer datos de brazos ---
    pose = []
    for i in [13, 14, 15, 16]: # codos y muñecas
        lm = result.pose_landmarks[0][i]
        pose.extend([lm.x, lm.y])

    # --- extraer datos de manos ---
    hands = []
    if hand_result.hand_landmarks:
        for i in range(2):
            if i < len(hand_result.hand_landmarks):
                for lm in hand_result.hand_landmarks[i]:
                    hands.extend([lm.x, lm.y])
            else:
                hands.extend([0.0] * (21 * 2))
    else:
        hands.extend([0.0] * (21 * 2 * 2))

    pose_w = (np.array(pose) * 0.2).tolist() # peso bajo para brazos
    hands_w = (np.array(hands) * 1.0).tolist() # peso completo para manos
    full_data = pose_w + hands_w

    sequence.append(full_data)
    if len(sequence) > SEQUENCE_LENGTH:
        sequence.pop(0)

    # --- extraer cara para emociones ---
    face = []
    for i in range(0, 11): # puntos de cara
        lm = result.pose_landmarks[0][i]
        face.extend([lm.x, lm.y])

    sequence_face.append(face)
    if len(sequence_face) > SEQUENCE_LENGTH:
        sequence_face.pop(0)

    # --- predecir emocion continuamente ---
    if modelo_emociones and len(sequence_face) == SEQUENCE_LENGTH:
        data_face = np.array(sequence_face, dtype=np.float64).flatten().reshape(1, -1)
        probs_emo = modelo_emociones.predict_proba(data_face)[0]
        conf_emo = max(probs_emo)
        if conf_emo >= CONFIDENCE_EMOCIONES:
            with estado_lock:
                estado["emocion"] = modelo_emociones.classes_[np.argmax(probs_emo)]

    # --- deteccion de movimiento ---
    if prev_frame_data is not None:
        movimiento = np.mean(np.abs(np.array(full_data) - np.array(prev_frame_data)))
    else:
        movimiento = 0.0
    prev_frame_data = full_data

    if movimiento > THRESHOLD_MOVIMIENTO:
        quiet_counter = 0
        moviendo = True
    else:
        quiet_counter += 1

    # --- predecir seña al terminar movimiento ---
    if model and moviendo and quiet_counter > SIN_MOVIMIENTO_FRAMES and len(sequence) == SEQUENCE_LENGTH:
        data_norm = normalize(sequence)
        data_flat = np.array(data_norm, dtype=np.float64).flatten().reshape(1, -1)

        probs = model.predict_proba(data_flat)[0]
        confianza = float(max(probs))
        palabra = model.classes_[np.argmax(probs)]

        if confianza >= CONFIDENCE_SENAS:
            historial_senas.append(palabra)
            if len(historial_senas) > HISTORIAL_SIZE:
                historial_senas.pop(0)
            palabra_estable = Counter(historial_senas).most_common(1)[0][0]

            with estado_lock:
                emocion = estado["emocion"]
                if emocion == "enojado":
                    estado["texto_sena"] = f"{palabra_estable} !"
                elif emocion == "confundido":
                    estado["texto_sena"] = f"{palabra_estable} ?"
                else:
                    estado["texto_sena"] = palabra_estable
                estado["confianza"] = confianza
        else:
            with estado_lock:
                estado["texto_sena"] = "..."

        sequence.clear()
        moviendo = False

    # --- dibujar indicador de movimiento en el frame ---
    color = (0, 255, 100) if moviendo and quiet_counter == 0 else (80, 80, 80)
    cv2.circle(frame, (frame.shape[1] - 30, 30), 12, color, -1) # circulo indicador

    return frame

def generar_video():
    """Generador que produce frames JPEG para el streaming al navegador"""
    while True:
        ret, frame = camera.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1) # espejar
        frame = procesar_frame(frame) # procesar y detectar

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80]) # comprimir a JPEG
        frame_bytes = buffer.tobytes()

        # formato multipart para streaming de video en el navegador
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ============================================================
# RUTAS DE FLASK
# ============================================================
@app.route('/') # ruta principal: sirve la pagina HTML
def index():
    return render_template('index.html')

@app.route('/video') # ruta de streaming de video
def video():
    return Response(
        generar_video(),
        mimetype='multipart/x-mixed-replace; boundary=frame' # formato de streaming
    )

@app.route('/estado') # ruta para obtener la traduccion actual via AJAX
def obtener_estado():
    with estado_lock:
        return jsonify(estado) # devuelve JSON con seña, emocion y confianza

# ============================================================
# INICIAR SERVIDOR
# ============================================================
if __name__ == '__main__':
    print("[INFO] Servidor iniciado en http://localhost:5000")
    app.run(debug=False, threaded=True) # threaded=True para manejar video + ajax al mismo tiempo
