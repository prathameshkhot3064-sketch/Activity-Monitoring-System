# feature_engineering.py
import numpy as np
import pandas as pd
import os
import joblib
from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data", "processed")
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")

CHANNEL_NAMES = ["acc_x", "acc_y", "acc_z"]


# ── Per-channel Time Domain ───────────────────────────────────────────────────

def time_features(signal):
    """Extract 13 time-domain features from a 1D signal."""
    return [
        np.mean(signal),
        np.std(signal),
        np.var(signal),
        np.max(signal),
        np.min(signal),
        np.max(signal) - np.min(signal),           # range
        np.median(signal),
        np.sqrt(np.mean(signal ** 2)),              # RMS
        np.mean(np.abs(signal - np.mean(signal))),  # MAD
        skew(signal),
        kurtosis(signal),
        np.percentile(signal, 25),
        np.percentile(signal, 75),
    ]


# ── Per-channel Frequency Domain ──────────────────────────────────────────────

def freq_features(signal, fs=50.0):
    """Extract 6 frequency-domain features from a 1D signal."""
    n        = len(signal)
    freqs    = rfftfreq(n, d=1.0 / fs)
    fft_vals = np.abs(rfft(signal))
    power    = fft_vals ** 2
    total    = np.sum(power) + 1e-10

    # Dominant frequency (skip DC component at index 0)
    dom_freq = freqs[np.argmax(fft_vals[1:]) + 1] if len(fft_vals) > 1 else 0.0

    # Band energies: 0-5Hz, 5-15Hz, 15-25Hz
    bands = [(0, 5), (5, 15), (15, 25)]
    band_energies = [
        np.sum(power[(freqs >= lo) & (freqs < hi)]) / total
        for lo, hi in bands
    ]

    return [
        dom_freq,
        np.sum(power) / n,                                                    # spectral energy
        -np.sum((power / total) * np.log(power / total + 1e-10)),            # spectral entropy
        *band_energies,
    ]


# ── Cross-channel Features ────────────────────────────────────────────────────

def cross_features(window):
    """Extract 6 cross-channel correlation + magnitude features."""
    x, y, z = window[:, 0], window[:, 1], window[:, 2]

    corr_xy = np.corrcoef(x, y)[0, 1]
    corr_xz = np.corrcoef(x, z)[0, 1]
    corr_yz = np.corrcoef(y, z)[0, 1]

    # Signal magnitude vector
    svm = np.sqrt(x**2 + y**2 + z**2)

    return [
        0.0 if np.isnan(corr_xy) else corr_xy,
        0.0 if np.isnan(corr_xz) else corr_xz,
        0.0 if np.isnan(corr_yz) else corr_yz,
        np.mean(svm),
        np.std(svm),
        np.max(svm),
    ]


# ── Full Feature Extraction ───────────────────────────────────────────────────

def extract_features(X_windows, fs=50.0):
    """
    Extract all features from windowed data.

    Args:
        X_windows: shape (n_windows, window_size, 3)
        fs: sampling frequency in Hz

    Returns:
        X_features: shape (n_windows, n_features)
    """
    all_features = []

    for i, window in enumerate(X_windows):
        feat = []

        # Time + frequency features per channel
        for ch in range(window.shape[1]):
            signal = window[:, ch]
            feat.extend(time_features(signal))
            feat.extend(freq_features(signal, fs=fs))

        # Cross-channel features
        feat.extend(cross_features(window))

        all_features.append(feat)

        if (i + 1) % 10000 == 0:
            print(f"  Processed {i + 1}/{len(X_windows)} windows...")

    return np.array(all_features)


# ── Feature Names ─────────────────────────────────────────────────────────────

def get_feature_names():
    """Return feature names matching the extract_features output."""
    names = []

    time_stats = ["mean", "std", "var", "max", "min", "range", "median",
                  "rms", "mad", "skew", "kurtosis", "q25", "q75"]
    freq_stats = ["dom_freq", "spec_energy", "spec_entropy",
                  "band_0_5", "band_5_15", "band_15_25"]

    for ch in CHANNEL_NAMES:
        for s in time_stats:
            names.append(f"{ch}_{s}")
        for s in freq_stats:
            names.append(f"{ch}_{s}")

    names += ["corr_xy", "corr_xz", "corr_yz", "svm_mean", "svm_std", "svm_max"]
    return names


# ── Standalone run ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    X_path = os.path.join(DATA_DIR, "X_windows.npy")
    y_path = os.path.join(DATA_DIR, "y_encoded.npy")

    print("Loading windows...")
    X_windows = np.load(X_path)
    y         = np.load(y_path)
    print(f"X_windows: {X_windows.shape} | y: {y.shape}")

    print("\nExtracting features...")
    X_features = extract_features(X_windows, fs=50.0)
    print(f"\n✅ Features extracted: {X_features.shape}")
    print(f"   Features per window: {X_features.shape[1]}")
    print(f"   Feature names: {get_feature_names()}")

    # Save for training step
    np.save(os.path.join(DATA_DIR, "X_features.npy"), X_features)
    np.save(os.path.join(DATA_DIR, "y_encoded.npy"),  y)
    print(f"\n✅ Saved:")
    print(f"   X_features → data/processed/X_features.npy  {X_features.shape}")
    print(f"   y_encoded  → data/processed/y_encoded.npy   {y.shape}")  