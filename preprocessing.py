# preprocessing.py
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy.signal import butter, filtfilt

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")
DATA_DIR    = os.path.join(PROJECT_DIR, "data", "processed")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

SENSOR_COLS = ["acc_x", "acc_y", "acc_z"]


# ── Cleaning ─────────────────────────────────────────────────────────────────

def clean_data(df):
    """Drop NaNs, reset index."""
    before = len(df)
    df = df.dropna(subset=SENSOR_COLS + ["activity"])
    df = df.reset_index(drop=True)
    print(f"  Dropped {before - len(df)} rows with NaN | Remaining: {len(df)}")
    return df


# ── Low-pass Filter ───────────────────────────────────────────────────────────

def butter_lowpass(data, cutoff=5.0, fs=50.0, order=4):
    """Apply Butterworth low-pass filter to remove noise."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, data)


def apply_filter(df, fs=50.0):
    """Apply low-pass filter to all sensor columns."""
    for col in SENSOR_COLS:
        if col in df.columns and len(df) > 20:
            df[col] = butter_lowpass(df[col].values, fs=fs)
    return df


# ── Scaling ───────────────────────────────────────────────────────────────────

def fit_and_save_scaler(df):
    """Fit StandardScaler on sensor columns and save to models/."""
    scaler = StandardScaler()
    scaler.fit(df[SENSOR_COLS])
    path = os.path.join(MODELS_DIR, "scaler.pkl")
    joblib.dump(scaler, path)
    print(f"  Scaler saved to {path}")
    return scaler


def apply_scaler(df, scaler):
    """Apply a fitted scaler to sensor columns."""
    df[SENSOR_COLS] = scaler.transform(df[SENSOR_COLS])
    return df


# ── Label Encoding ────────────────────────────────────────────────────────────

def fit_and_save_encoder(y):
    """Fit LabelEncoder on activity labels and save to models/."""
    encoder = LabelEncoder()
    encoder.fit(y)
    path = os.path.join(MODELS_DIR, "label_encoder.pkl")
    joblib.dump(encoder, path)
    print(f"  Label encoder saved → {len(encoder.classes_)} classes: {list(encoder.classes_)}")
    return encoder


# ── Windowing ─────────────────────────────────────────────────────────────────

def create_windows(df, window_size=128, step_size=64):
    """
    Slide a window over sensor data and assign majority label per window.

    Returns:
        X: (n_windows, window_size, n_sensors)
        y: (n_windows,) string labels
    """
    data   = df[SENSOR_COLS].values
    labels = df["activity"].values

    X, y = [], []
    for start in range(0, len(data) - window_size + 1, step_size):
        end    = start + window_size
        window = data[start:end]
        # Majority vote for window label
        window_labels = labels[start:end]
        unique, counts = np.unique(window_labels, return_counts=True)
        majority_label = unique[np.argmax(counts)]
        X.append(window)
        y.append(majority_label)

    return np.array(X), np.array(y)


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def preprocess_pipeline(df, window_size=128, step_size=64, fs=50.0):
    """
    Full preprocessing pipeline:
      clean → filter → scale → window → encode labels

    Returns:
        X_windows : (n_windows, window_size, 3)
        y_encoded : (n_windows,)
        scaler    : fitted StandardScaler
        encoder   : fitted LabelEncoder
    """
    print("Step 1: Cleaning...")
    df = clean_data(df)

    print("Step 2: Applying low-pass filter...")
    df = apply_filter(df, fs=fs)

    print("Step 3: Scaling sensor data...")
    scaler = fit_and_save_scaler(df)
    df     = apply_scaler(df, scaler)

    print("Step 4: Creating windows...")
    X_windows, y_labels = create_windows(df, window_size=window_size, step_size=step_size)
    print(f"  Windows: {X_windows.shape} | Labels: {y_labels.shape}")

    print("Step 5: Encoding labels...")
    encoder   = fit_and_save_encoder(y_labels)
    y_encoded = encoder.transform(y_labels)

    return X_windows, y_encoded, scaler, encoder


# ── Standalone run ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    input_path = os.path.join(DATA_DIR, "combined_dataset.csv")

    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    print(f"Loaded: {df.shape}")

    X_windows, y_encoded, scaler, encoder = preprocess_pipeline(
        df,
        window_size=128,
        step_size=64,
        fs=50.0,
    )

    # Save for next steps
    np.save(os.path.join(DATA_DIR, "X_windows.npy"), X_windows)
    np.save(os.path.join(DATA_DIR, "y_encoded.npy"),  y_encoded)
    print(f"\n✅ Saved:")
    print(f"   X_windows → data/processed/X_windows.npy  {X_windows.shape}")
    print(f"   y_encoded → data/processed/y_encoded.npy  {y_encoded.shape}")
    print(f"\nLabel mapping:")
    for i, label in enumerate(encoder.classes_):
        print(f"  {i:2d} → {label}")