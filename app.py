from flask import Flask, request, jsonify
import joblib
import json
import numpy as np
import warnings
import os

from scipy.fft import fft, fftfreq
from scipy.stats import skew, kurtosis
from scipy.signal import savgol_filter

warnings.filterwarnings('ignore')

app = Flask(__name__)

# ============================================================
# LOAD MODELS
# ============================================================

print("Loading models...")

model_l1 = joblib.load('model_l1.pkl')
model_l2 = joblib.load('model_l2.pkl')
scaler   = joblib.load('scaler.pkl')
le       = joblib.load('label_encoder_l2.pkl')

with open('feature_columns.json') as f:
    FEATURE_COLS = json.load(f)

with open('label_map_l1.json') as f:
    LABEL_MAP_L1 = {int(k): v for k, v in json.load(f).items()}

print(f"✅ Models loaded. Features: {len(FEATURE_COLS)}")

# ============================================================
# CONSTANTS
# ============================================================

SAMPLING_RATE = 100

TREMOR_LABELS = {
    'I'   : 'Pure Resting (4-6 Hz)',
    'II-R': 'Mixed Re-emergent (4-8 Hz)',
    'II-C': 'Mixed Continuous (4-8 Hz)',
    'III' : 'Action (8-12 Hz)',
    'IV'  : 'Mixed Different (>1.5 Hz diff)'
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def dominant_freq(signal):
    try:
        n = len(signal)
        fft_vals = np.abs(fft(signal))
        freqs = fftfreq(n, 1 / SAMPLING_RATE)

        mask = freqs > 0
        freqs = freqs[mask]
        fft_vals = fft_vals[mask]

        if len(fft_vals) > 0:
            return freqs[np.argmax(fft_vals)]
    except:
        pass
    return 0.0


def preprocess(ax, ay, az, gx, gy, gz):
    try:
        ax = savgol_filter(ax, 11, 3)
        ay = savgol_filter(ay, 11, 3)
        az = savgol_filter(az, 11, 3)
        gx = savgol_filter(gx, 11, 3)
        gy = savgol_filter(gy, 11, 3)
        gz = savgol_filter(gz, 11, 3)
    except:
        pass
    return ax, ay, az, gx, gy, gz


def extract_features(ax, ay, az, gx, gy, gz):

    features = {}

    accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag  = np.sqrt(gx**2 + gy**2 + gz**2)

    features['accel_freq'] = dominant_freq(accel_mag)
    features['gyro_freq']  = dominant_freq(gyro_mag)

    for name, sig in zip(
        ['Ax','Ay','Az','Gx','Gy','Gz'],
        [ax, ay, az, gx, gy, gz]
    ):
        features[f'{name}_mean'] = np.mean(sig)
        features[f'{name}_std']  = np.std(sig)
        features[f'{name}_max']  = np.max(sig)
        features[f'{name}_min']  = np.min(sig)

        try:
            features[f'{name}_skew'] = skew(sig)
            features[f'{name}_kurt'] = kurtosis(sig)
        except:
            features[f'{name}_skew'] = 0
            features[f'{name}_kurt'] = 0

    return features


def prepare_input(features):
    return np.array([features.get(col, 0.0) for col in FEATURE_COLS]).reshape(1, -1)


# ============================================================
# ROUTES
# ============================================================

@app.route('/')
def home():
    return "Parkinson API running"


@app.route('/health')
def health():
    return jsonify({"status": "ok"})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        required = ['Ax','Ay','Az','Gx','Gy','Gz']
        for k in required:
            if k not in data:
                return jsonify({"error": f"Missing {k}"}), 400

        ax = np.array(data['Ax'], dtype=float)
        ay = np.array(data['Ay'], dtype=float)
        az = np.array(data['Az'], dtype=float)
        gx = np.array(data['Gx'], dtype=float)
        gy = np.array(data['Gy'], dtype=float)
        gz = np.array(data['Gz'], dtype=float)

        # 🔥 Flexible window size (important for Arduino)
        min_len = min(len(ax), len(ay), len(az), len(gx), len(gy), len(gz))
        if min_len < 10:
            return jsonify({"error": "Too few samples"}), 400

        ax, ay, az, gx, gy, gz = (
            ax[:min_len], ay[:min_len], az[:min_len],
            gx[:min_len], gy[:min_len], gz[:min_len]
        )

        # Preprocess
        ax, ay, az, gx, gy, gz = preprocess(ax, ay, az, gx, gy, gz)

        # Features
        features = extract_features(ax, ay, az, gx, gy, gz)

        X = prepare_input(features)
        X = scaler.transform(X)

        # Level 1
        pred1 = model_l1.predict(X)[0]
        prob1 = model_l1.predict_proba(X)[0]
        conf1 = float(np.max(prob1))

        disease = LABEL_MAP_L1.get(int(pred1), "Unknown")

        result = {
            "disease": disease,
            "disease_confidence": round(conf1, 4),
            "tremor_type": None,
            "tremor_label": None,
            "tremor_confidence": None
        }

        # Level 2
        if int(pred1) == 1:
            pred2 = model_l2.predict(X)[0]
            prob2 = model_l2.predict_proba(X)[0]
            conf2 = float(np.max(prob2))

            t_type = le.inverse_transform([pred2])[0]

            result.update({
                "tremor_type": t_type,
                "tremor_label": TREMOR_LABELS.get(t_type, t_type),
                "tremor_confidence": round(conf2, 4)
            })

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================================
# RUN (RENDER COMPATIBLE)
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)