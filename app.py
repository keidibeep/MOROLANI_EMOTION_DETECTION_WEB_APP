from flask import Flask, render_template, request, jsonify, send_from_directory
import os, base64, uuid, sqlite3, datetime, io, json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_ROOT, "emotion_recognizer_model.h5")

# load model (lazy load on first request to avoid startup errors if missing)
model = None
def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Trained model not found at " + MODEL_PATH)
        model = load_model(MODEL_PATH)
    return model

# simple mapping (adjust if your model uses different labels)
EMOTIONS = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(APP_ROOT, 'database_images')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
DB_PATH = os.path.join(APP_ROOT, 'app_database.db')

# initialize DB
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(\"\"\"CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT,
        image_path TEXT,
        result TEXT,
        timestamp TEXT
    )\"\"\")
    conn.commit()
    conn.close()

init_db()

def save_record(name, image_filename, result):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    ts = datetime.datetime.utcnow().isoformat()
    rid = str(uuid.uuid4())
    c.execute("INSERT INTO users (id,name,image_path,result,timestamp) VALUES (?,?,?,?,?)",
              (rid, name, image_filename, json.dumps(result), ts))
    conn.commit()
    conn.close()
    return rid

def prepare_image(img_pil, target_size=(48,48)):
    # convert to grayscale and resize if needed (many emotion models expect 48x48 grayscale)
    img = img_pil.convert('L').resize(target_size)
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=-1)  # (48,48,1)
    arr = np.expand_dims(arr, axis=0)   # (1,48,48,1)
    return arr

@app.route(\"/\")
def index():
    return render_template(\"index.html\")

@app.route(\"/predict_image\", methods=[\"POST\"])
def predict_image():
    name = request.form.get(\"name\", \"anonymous\")
    imgdata = request.form.get(\"image_data\")
    if not imgdata:
        return jsonify({\"error\":\"no image data\"}), 400
    # image data is expected to be \"data:image/png;base64,....\"
    header, encoded = imgdata.split(\",\",1) if \",\" in imgdata else (\"\", imgdata)
    try:
        img_bytes = base64.b64decode(encoded)
    except Exception as e:
        return jsonify({\"error\":\"invalid base64\"}), 400
    img = Image.open(io.BytesIO(img_bytes))
    # save file
    fname = f\"{uuid.uuid4().hex}.png\"
    fpath = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    img.save(fpath)
    # predict
    try:
        m = get_model()
        X = prepare_image(img)
        preds = m.predict(X)[0]
        top_idx = int(np.argmax(preds))
        result = {\"label\": EMOTIONS[top_idx], \"scores\": preds.tolist()}
    except Exception as e:
        return jsonify({\"error\":\"model error\", \"detail\": str(e)}), 500
    save_record(name, fpath, result)
    return jsonify(result)

@app.route(\"/static/<path:filename>\")
def static_files(filename):
    return send_from_directory(os.path.join(APP_ROOT,\"static\"), filename)

if __name__ == \"__main__\":
    app.run(debug=True, host=\"0.0.0.0\", port=5000)
