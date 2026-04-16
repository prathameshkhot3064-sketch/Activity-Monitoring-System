# esp32_realtime.py
"""
Real-time activity recognition using ESP32 + MPU6050.
Drop-in replacement for phyphox_realtime.py.
Same models, same predict_window(), same email report, same dashboard.

Run with:
    python src/esp32_realtime.py
"""

import os, sys, json, time, socket, warnings
import numpy as np
import joblib
import pandas as pd
from collections import deque, Counter
from datetime import datetime
from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
UDP_HOST     = "0.0.0.0"   # listen on all interfaces
UDP_PORT     = 5005
WINDOW_SIZE  = 128         # must match your training window_size
SAMPLE_RATE  = 50.0        # Hz — must match your scaler training rate

# ── Paths (identical to phyphox_realtime.py) ──────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR  = os.path.abspath(os.path.join(BASE_DIR, ".."))
MODELS_DIR   = os.path.join(PROJECT_DIR, "models")
STATE_FILE   = os.path.join(PROJECT_DIR, "data", "processed", "live_state.json")
EMAIL_CONFIG = os.path.join(PROJECT_DIR, "src", "email_config.json")
os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)

# ── Load Models (same as phyphox_realtime.py) ─────────────────────────────────
print("Loading models...")
model   = joblib.load(os.path.join(MODELS_DIR, "xgb_model.pkl"))
model.verbose = 0
scaler  = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
iso     = joblib.load(os.path.join(MODELS_DIR, "anomaly_model.pkl"))
print(f"✅ Models loaded | {len(encoder.classes_)} classes")

# ── Session Tracking (identical to phyphox_realtime.py) ───────────────────────
buffer         = deque(maxlen=WINDOW_SIZE)
sample_count   = 0
pred_count     = 0
activity_log   = []
anomaly_events = []
session_start  = datetime.now()

# ── Feature Extraction (copy from phyphox_realtime.py — must stay identical) ──

def time_features(signal):
    return [
        np.mean(signal), np.std(signal), np.var(signal),
        np.max(signal), np.min(signal),
        np.max(signal) - np.min(signal),
        np.median(signal),
        np.sqrt(np.mean(signal ** 2)),
        np.mean(np.abs(signal - np.mean(signal))),
        float(skew(signal)), float(kurtosis(signal)),
        np.percentile(signal, 25), np.percentile(signal, 75),
    ]

def freq_features(signal, fs=50.0):
    n        = len(signal)
    freqs    = rfftfreq(n, d=1.0 / fs)
    fft_vals = np.abs(rfft(signal))
    power    = fft_vals ** 2
    total    = np.sum(power) + 1e-10
    dom_freq = freqs[np.argmax(fft_vals[1:]) + 1] if len(fft_vals) > 1 else 0.0
    bands    = [(0, 5), (5, 15), (15, 25)]
    band_e   = [np.sum(power[(freqs >= lo) & (freqs < hi)]) / total
                for lo, hi in bands]
    return [dom_freq, np.sum(power) / n,
            -np.sum((power / total) * np.log(power / total + 1e-10)), *band_e]

def cross_features(window):
    x, y, z = window[:, 0], window[:, 1], window[:, 2]
    def safe_corr(a, b):
        c = np.corrcoef(a, b)[0, 1]
        return 0.0 if np.isnan(c) else float(c)
    svm = np.sqrt(x**2 + y**2 + z**2)
    return [safe_corr(x,y), safe_corr(x,z), safe_corr(y,z),
            np.mean(svm), np.std(svm), np.max(svm)]

def extract_features(window):
    feat = []
    for ch in range(window.shape[1]):
        feat.extend(time_features(window[:, ch]))
        feat.extend(freq_features(window[:, ch]))
    feat.extend(cross_features(window))
    return np.array(feat)


# ── Prediction (identical to phyphox_realtime.py) ─────────────────────────────

def predict_window(window):
    df       = pd.DataFrame(window, columns=["acc_x", "acc_y", "acc_z"])
    scaled   = scaler.transform(df)
    features = extract_features(scaled).reshape(1, -1)

    pred_enc   = model.predict(features)[0]
    pred_proba = model.predict_proba(features)[0]
    confidence = float(np.max(pred_proba))
    activity   = encoder.inverse_transform([pred_enc])[0]

    anom_score = float(iso.decision_function(features)[0])
    is_anomaly = anom_score < 0

    return {
        "activity":      activity,
        "confidence":    round(confidence * 100, 1),
        "anomaly_score": round(anom_score, 4),
        "is_anomaly":    bool(is_anomaly),
        "alert":         "ANOMALY DETECTED" if is_anomaly else None,
        "timestamp":     time.strftime("%H:%M:%S"),
        "samples":       sample_count,
        "predictions":   pred_count,
        "buffer_size":   len(buffer),
    }

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


# ── UDP Socket Setup ──────────────────────────────────────────────────────────

def setup_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_HOST, UDP_PORT))
    sock.settimeout(5.0)   # 5s timeout to detect ESP32 disconnect
    print(f"✅ Listening for ESP32 on UDP port {UDP_PORT}")
    return sock


# ── Main Loop ─────────────────────────────────────────────────────────────────

def run():
    global sample_count, pred_count

    print(f"\n{'='*55}")
    print(f"  Elderly Activity Monitor — ESP32 Mode")
    print(f"{'='*55}")
    print(f"  UDP Port   : {UDP_PORT}")
    print(f"  Window     : {WINDOW_SIZE} samples @ {SAMPLE_RATE}Hz")
    print(f"  Email      : {'✅ Configured' if os.path.exists(EMAIL_CONFIG) else '⚠️  Not configured'}")
    print(f"{'='*55}")
    print(f"  Waiting for ESP32 to connect...")
    print(f"  (Upload sketch and reset ESP32 now)\n")

    sock = setup_socket()
    consecutive_errors = 0

    print(f"{'─'*55}")
    print(f"{'Time':<10} {'Activity':<22} {'Conf':>6} {'Status':>12}")
    print(f"{'─'*55}")

    save_state({
        "activity": "waiting...", "confidence": 0,
        "is_anomaly": False, "anomaly_score": 0,
        "alert": None, "timestamp": time.strftime("%H:%M:%S"),
        "samples": 0, "predictions": 0, "buffer_size": 0,
        "acc_x": 0, "acc_y": 0, "acc_z": 0,
    })

    try:
        while True:
            try:
                data, addr = sock.recvfrom(256)
                packet     = json.loads(data.decode("utf-8"))

                # Key names from ESP32 sketch: ax, ay, az
                ax = float(packet["ax"])
                ay = float(packet["ay"])
                az = float(packet["az"])

                # ── IMPORTANT: unit normalisation ─────────────────────────────
                # phyphox_realtime.py divides by 9.81 to convert m/s² → g
                # Your scaler was trained on that normalised data, so do the same
                x = ax / 9.81
                y = ay / 9.81
                z = az / 9.81
                # ──────────────────────────────────────────────────────────────

                buffer.append([x, y, z])
                sample_count += 1
                consecutive_errors = 0

                if len(buffer) == WINDOW_SIZE:
                    window     = np.array(buffer)
                    prediction = predict_window(window)
                    prediction.update({
                        "acc_x": round(ax, 3),
                        "acc_y": round(ay, 3),
                        "acc_z": round(az, 3),
                    })
                    save_state(prediction)
                    pred_count += 1

                    activity_log.append({
                        "timestamp":  prediction["timestamp"],
                        "activity":   prediction["activity"],
                        "confidence": prediction["confidence"],
                        "is_anomaly": prediction["is_anomaly"],
                    })
                    if prediction["is_anomaly"]:
                        anomaly_events.append(prediction["timestamp"])

                    status = "⚠️  ANOMALY" if prediction["is_anomaly"] else "✅ Normal"
                    print(f"{prediction['timestamp']:<10} "
                          f"{prediction['activity'].upper():<22} "
                          f"{prediction['confidence']:>5}% "
                          f"{status:>12}")

            except socket.timeout:
                consecutive_errors += 1
                if consecutive_errors == 1:
                    print("⚠️  No data from ESP32 — check WiFi / sketch")
                if consecutive_errors > 6:
                    print("❌ ESP32 disconnected for 30s. Stopping.")
                    break

            except (json.JSONDecodeError, KeyError) as e:
                print(f"⚠️  Bad packet: {e}")

            except Exception as e:
                print(f"⚠️  Error: {e}")
                time.sleep(0.1)

    except KeyboardInterrupt:
        pass
    finally:
        sock.close()

    # ── Session End ───────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Session Summary")
    print(f"{'='*55}")
    print(f"  Total samples    : {sample_count}")
    print(f"  Total predictions: {pred_count}")
    print(f"  Total anomalies  : {len(anomaly_events)}")
    if activity_log:
        top = Counter(e["activity"] for e in activity_log).most_common(3)
        print(f"  Top activities   : {', '.join([f'{a}({c})' for a,c in top])}")
    print(f"{'='*55}")

    # Reuse phyphox email function (import to avoid duplicating it)
    try:
        sys.path.insert(0, BASE_DIR)
        from phyphox_realtime import send_email_report
        send_email_report()
    except Exception as e:
        print(f"⚠️  Email not sent: {e}")


if __name__ == "__main__":
    run()