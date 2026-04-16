# predict.py
import os
import warnings
import numpy as np
import pandas as pd
import joblib
from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq

# Suppress sklearn feature name warning
warnings.filterwarnings("ignore", category=UserWarning)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")

# ── Load Models ───────────────────────────────────────────────────────────────
print("Loading models...")
model   = joblib.load(os.path.join(MODELS_DIR, "activity_model.pkl"))
scaler  = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
iso     = joblib.load(os.path.join(MODELS_DIR, "anomaly_model.pkl"))
print(f"✅ Models loaded | {len(encoder.classes_)} activity classes")


# ── Feature Extraction (must match feature_engineering.py exactly) ────────────

def time_features(signal):
    """13 time-domain features from a 1D signal."""
    return [
        np.mean(signal),
        np.std(signal),
        np.var(signal),
        np.max(signal),
        np.min(signal),
        np.max(signal) - np.min(signal),            # range
        np.median(signal),
        np.sqrt(np.mean(signal ** 2)),              # RMS
        np.mean(np.abs(signal - np.mean(signal))),  # MAD
        skew(signal),
        kurtosis(signal),
        np.percentile(signal, 25),
        np.percentile(signal, 75),
    ]


def freq_features(signal, fs=50.0):
    """6 frequency-domain features from a 1D signal."""
    n        = len(signal)
    freqs    = rfftfreq(n, d=1.0 / fs)
    fft_vals = np.abs(rfft(signal))
    power    = fft_vals ** 2
    total    = np.sum(power) + 1e-10
    dom_freq = freqs[np.argmax(fft_vals[1:]) + 1] if len(fft_vals) > 1 else 0.0
    bands    = [(0, 5), (5, 15), (15, 25)]
    band_energies = [
        np.sum(power[(freqs >= lo) & (freqs < hi)]) / total
        for lo, hi in bands
    ]
    return [
        dom_freq,
        np.sum(power) / n,
        -np.sum((power / total) * np.log(power / total + 1e-10)),  # spectral entropy
        *band_energies,
    ]


def cross_features(window):
    """6 cross-channel features: correlations + signal magnitude."""
    x, y, z = window[:, 0], window[:, 1], window[:, 2]
    corr_xy  = np.corrcoef(x, y)[0, 1]
    corr_xz  = np.corrcoef(x, z)[0, 1]
    corr_yz  = np.corrcoef(y, z)[0, 1]
    svm      = np.sqrt(x**2 + y**2 + z**2)
    return [
        0.0 if np.isnan(corr_xy) else corr_xy,
        0.0 if np.isnan(corr_xz) else corr_xz,
        0.0 if np.isnan(corr_yz) else corr_yz,
        np.mean(svm),
        np.std(svm),
        np.max(svm),
    ]


def extract_features_from_window(window):
    """
    Extract all 63 features from a single window.
    window: np.array shape (128, 3) — already scaled
    Returns: np.array shape (63,)
    """
    feat = []
    for ch in range(window.shape[1]):
        signal = window[:, ch]
        feat.extend(time_features(signal))
        feat.extend(freq_features(signal))
    feat.extend(cross_features(window))
    return np.array(feat)


# ── Core Prediction ───────────────────────────────────────────────────────────

def predict_window(window):
    """
    Predict activity from a single raw sensor window.

    Args:
        window: np.array shape (128, 3)
                columns = [acc_x, acc_y, acc_z]
                units   = m/s² (gravity ~9.8 on Z when upright)

    Returns:
        dict with keys: activity, confidence, anomaly_score, is_anomaly, alert
    """
    if window.shape != (128, 3):
        raise ValueError(f"Expected window shape (128, 3), got {window.shape}")

    # Scale sensor data — pass as DataFrame to match fitted scaler
    window_df     = pd.DataFrame(window, columns=["acc_x", "acc_y", "acc_z"])
    window_scaled = scaler.transform(window_df)

    # Extract 63 features
    features = extract_features_from_window(window_scaled).reshape(1, -1)

    # Activity classification
    pred_encoded = model.predict(features)[0]
    pred_proba   = model.predict_proba(features)[0]
    confidence   = float(np.max(pred_proba))
    activity     = encoder.inverse_transform([pred_encoded])[0]

    # Anomaly detection
    anomaly_score = float(iso.decision_function(features)[0])
    is_anomaly    = anomaly_score < 0

    # Alert logic
    alert = None
    if is_anomaly:
        alert = "⚠️  ANOMALY DETECTED — Unusual movement pattern!"
    elif confidence < 0.5:
        alert = "❓ LOW CONFIDENCE — Uncertain prediction"

    return {
        "activity":      activity,
        "confidence":    round(confidence * 100, 1),
        "anomaly_score": round(anomaly_score, 4),
        "is_anomaly":    is_anomaly,
        "alert":         alert,
    }


def predict_batch(windows):
    """
    Predict activities for multiple windows.

    Args:
        windows: np.array shape (n, 128, 3)

    Returns:
        list of prediction dicts
    """
    results = []
    for i, window in enumerate(windows):
        result = predict_window(window)
        result["window_idx"] = i
        results.append(result)
    return results


def print_result(result):
    """Pretty print a single prediction result."""
    print("\n" + "="*45)
    print(f"  Activity      : {result['activity'].upper()}")
    print(f"  Confidence    : {result['confidence']}%")
    print(f"  Anomaly Score : {result['anomaly_score']}")
    print(f"  Is Anomaly    : {'YES ⚠️' if result['is_anomaly'] else 'No ✅'}")
    if result["alert"]:
        print(f"  Alert         : {result['alert']}")
    print("="*45)


# ── Realistic Sensor Simulators ───────────────────────────────────────────────

def simulate_walking():
    """
    Walking: ~1.8Hz step frequency, gravity on Z (~9.8),
    periodic sinusoidal movement on X and Y.
    """
    t = np.linspace(0, 2.56, 128)
    x = 1.5 * np.sin(2 * np.pi * 1.8 * t) + np.random.normal(0, 0.1, 128)
    y = 0.8 * np.sin(2 * np.pi * 1.8 * t + 1.0) + np.random.normal(0, 0.1, 128)
    z = 9.8 + 0.5 * np.sin(2 * np.pi * 1.8 * t) + np.random.normal(0, 0.1, 128)
    return np.stack([x, y, z], axis=1)


def simulate_sitting():
    """
    Sitting: near-static signal, gravity fully on Z (~9.81),
    minimal noise on X and Y.
    """
    x = np.random.normal(0.0,  0.02, 128)
    y = np.random.normal(0.0,  0.02, 128)
    z = np.random.normal(9.81, 0.02, 128)
    return np.stack([x, y, z], axis=1)


def simulate_jogging():
    """
    Jogging: higher frequency (~2.5Hz), larger amplitude than walking,
    more vertical bounce on Z.
    """
    t = np.linspace(0, 2.56, 128)
    x = 3.5 * np.sin(2 * np.pi * 2.5 * t) + np.random.normal(0, 0.2, 128)
    y = 2.0 * np.sin(2 * np.pi * 2.5 * t + 0.8) + np.random.normal(0, 0.2, 128)
    z = 9.8 + 2.0 * np.sin(2 * np.pi * 2.5 * t) + np.random.normal(0, 0.2, 128)
    return np.stack([x, y, z], axis=1)


def simulate_fall():
    """
    Fall event:
      - Normal walking before fall (samples 0-29)
      - Brief freefall — all axes near 0 (samples 30-44)
      - Hard impact spike ±25 m/s² (samples 45-49)
      - Post-fall stillness (samples 50-127)
    """
    window = np.zeros((128, 3))

    # Normal walking lead-up
    walking = simulate_walking()
    window[:30] = walking[:30]

    # Freefall — gravity disappears
    window[30:45] = np.random.normal(0, 0.3, (15, 3))

    # Impact — massive spike
    window[45:50] = np.random.normal(0, 25.0, (5, 3))

    # Post-fall stillness — lying on ground
    window[50:, 0] = np.random.normal(0.0,  0.02, 78)
    window[50:, 1] = np.random.normal(0.0,  0.02, 78)
    window[50:, 2] = np.random.normal(9.81, 0.02, 78)

    return window


def simulate_standing():
    """
    Standing: very similar to sitting but slight sway on X/Y.
    """
    x = np.random.normal(0.0,  0.08, 128)
    y = np.random.normal(0.0,  0.08, 128)
    z = np.random.normal(9.81, 0.05, 128)
    return np.stack([x, y, z], axis=1)


def simulate_ascending_stairs():
    """
    Ascending stairs: slower cadence than walking (~1.2Hz),
    stronger vertical component on Z.
    """
    t = np.linspace(0, 2.56, 128)
    x = 1.2 * np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.15, 128)
    y = 0.6 * np.sin(2 * np.pi * 1.2 * t + 0.5) + np.random.normal(0, 0.15, 128)
    z = 9.8 + 1.8 * np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.15, 128)
    return np.stack([x, y, z], axis=1)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n── Test 1: Walking ──")
    result = predict_window(simulate_walking())
    print_result(result)

    print("\n── Test 2: Sitting ──")
    result = predict_window(simulate_sitting())
    print_result(result)

    print("\n── Test 3: Jogging ──")
    result = predict_window(simulate_jogging())
    print_result(result)

    print("\n── Test 4: Standing ──")
    result = predict_window(simulate_standing())
    print_result(result)

    print("\n── Test 5: Ascending Stairs ──")
    result = predict_window(simulate_ascending_stairs())
    print_result(result)

    print("\n── Test 6: Fall (Anomaly Detection) ──")
    result = predict_window(simulate_fall())
    print_result(result)

    print("\n── Test 7: Batch Prediction (5 windows with gravity) ──")
    random_windows          = np.random.normal(0, 1, (5, 128, 3))
    random_windows[:, :, 2] += 9.8   # add gravity to Z axis
    batch_results           = predict_batch(random_windows)
    print(f"\n  {'Window':<8} {'Activity':<22} {'Confidence':>10} {'Anomaly':>10}")
    print("  " + "-"*55)
    for r in batch_results:
        anomaly_str = "YES ⚠️" if r["is_anomaly"] else "No ✅"
        print(f"  {r['window_idx']:<8} {r['activity']:<22} "
              f"{r['confidence']:>9}%  {anomaly_str:>10}")