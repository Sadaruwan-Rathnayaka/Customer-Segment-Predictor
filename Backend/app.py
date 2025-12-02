# app.py
import os
import traceback
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# -------------------------
# Configuration
# -------------------------
MODEL_FILENAME = "kmeans_mall.joblib"
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)
STATIC_DIR = os.path.join(BASE_DIR, "static")  # put index.html here if you want Flask to serve it

# Final cluster map you provided (uppercase labels)
CLUSTER_MAP = {
    0: 'STANDARD',
    1: 'TARGET',
    2: 'CARELESS',
    3: 'CAREFUL',
    4: 'SENSIBLE'
}

# -------------------------
# App init
# -------------------------
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
CORS(app)  # enable CORS for dev; restrict in production

# -------------------------
# Load model at startup
# -------------------------
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print(f"Loaded model from {MODEL_PATH}")
        print("Cluster centers:", getattr(model, "cluster_centers_", None))
    except Exception as e:
        print("Failed to load model:", e)
        traceback.print_exc()
        model = None
else:
    print(f"Model file not found at: {MODEL_PATH}. Start server and upload model via /api/upload_model or place file next to app.py")

# -------------------------
# Helpers
# -------------------------
def parse_input_json(data):
    """Accept different key names and return floats (income, spending)."""
    if not isinstance(data, dict):
        raise ValueError("JSON body required")

    # flexible names
    if 'income' in data:
        income = data['income']
    elif 'annual_income' in data:
        income = data['annual_income']
    else:
        income = None

    if 'spending' in data:
        spending = data['spending']
    elif 'spending_score' in data:
        spending = data['spending_score']
    else:
        spending = None

    if income is None or spending is None:
        raise ValueError("Provide 'income' and 'spending' (or 'annual_income' and 'spending_score') in JSON body")

    try:
        income_f = float(income)
        spending_f = float(spending)
    except Exception:
        raise ValueError("Income and spending must be numeric")

    return income_f, spending_f

# -------------------------
# Routes
# -------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})

# accept both /predict and /api/predict
@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    global model
    try:
        if model is None:
            return jsonify({"error": "Model not loaded on server."}), 500

        data = request.get_json(force=True, silent=True)
        income, spending = parse_input_json(data)

        # model expects [[income, spending]]
        cluster_idx = int(model.predict([[income, spending]])[0])
        label = CLUSTER_MAP.get(cluster_idx, f"Cluster_{cluster_idx}")

        return jsonify({
            "segment": label,
            "cluster_index": cluster_idx,
            "input": {"income": income, "spending": spending}
        })
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": "internal server error"}), 500

@app.route("/api/upload_model", methods=["POST"])
def upload_model():
    """
    Uploads a .joblib or .pkl model file. Saves as MODEL_FILENAME and attempts to load it.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files['file']
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    if not f.filename.lower().endswith(('.joblib', '.pkl')):
        return jsonify({"error": "Only .joblib or .pkl files allowed"}), 400

    try:
        save_path = MODEL_PATH
        f.save(save_path)
    except Exception as e:
        return jsonify({"error": "Failed to save file", "details": str(e)}), 500

    # try to load
    global model
    try:
        model = joblib.load(MODEL_PATH)
        return jsonify({"status": "model_uploaded", "cluster_centers": getattr(model, "cluster_centers_", None)})
    except Exception as e:
        # cleanup bad file
        try:
            os.remove(MODEL_PATH)
        except Exception:
            pass
        traceback.print_exc()
        return jsonify({"error": "Uploaded but failed to load model", "details": str(e)}), 500

@app.route("/api/download_model", methods=["GET"])
def download_model():
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Model not found"}), 404
    return send_from_directory(BASE_DIR, MODEL_FILENAME, as_attachment=True)

# Serve frontend index if static/index.html exists
@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve(path):
    # If root or a path that exists under static, serve it; otherwise return index.html for SPA
    if path != "" and os.path.exists(os.path.join(STATIC_DIR, path)):
        return send_from_directory(STATIC_DIR, path)
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return send_from_directory(STATIC_DIR, "index.html")
    return jsonify({"message": "Backend running. Place frontend 'index.html' in the static/ folder or call /health and /api/predict."})

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    # Use 127.0.0.1 for local dev; change host to 0.0.0.0 for external access
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
