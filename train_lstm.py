# train_lstm.py
"""
Lightweight CNN-LSTM model for elderly activity recognition.
CNN extracts local motion patterns → LSTM learns temporal sequences.

Faster than pure LSTM:
  BiLSTM  → 327K params → ~4 hours on CPU
  CNN-LSTM→  85K params → ~25 minutes on CPU

Input:  X_windows.npy  shape (105548, 128, 3)
Output: lstm_model.keras + lstm_history.npy
"""

import os
import sys
import numpy as np
import joblib
import warnings

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "2"
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data", "processed")
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ── Check TensorFlow ──────────────────────────────────────────────────────────
def check_tensorflow():
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__} found")
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            print(f"✅ GPU available: {gpus}")
        else:
            print("ℹ️  No GPU — training on CPU (~25 min)")
        return tf
    except ImportError:
        print("❌ TensorFlow not found! Run: pip install tensorflow")
        sys.exit(1)


# ── Load Data ─────────────────────────────────────────────────────────────────

def load_data():
    print("Loading windowed data...")
    X = np.load(os.path.join(DATA_DIR, "X_windows.npy"))  # (105548, 128, 3)
    y = np.load(os.path.join(DATA_DIR, "y_encoded.npy"))  # (105548,)
    print(f"X: {X.shape} | y: {y.shape}")
    print(f"Classes: {len(np.unique(y))} | "
          f"Min/Max samples per class: {np.bincount(y).min()} / {np.bincount(y).max()}")
    return X, y


# ── Build CNN-LSTM Model ──────────────────────────────────────────────────────

def build_cnn_lstm(input_shape, n_classes):
    """
    Architecture:
      Input (128, 3)
        -> Conv1D (extract local motion patterns)
        -> Conv1D (deeper patterns)
        -> MaxPooling (downsample 128 -> 32)
        -> LSTM (learn temporal sequence on compressed data)
        -> Dense -> Output (26 classes)

    Why faster than BiLSTM:
      - CNN reduces sequence length 128 -> 32 before LSTM
      - LSTM only processes 32 steps instead of 128
      - 4x fewer LSTM computations overall
    """
    from tensorflow.keras.models import Sequential # pyright: ignore[reportMissingModuleSource]
    from tensorflow.keras.layers import ( # pyright: ignore[reportMissingModuleSource]
        Conv1D, MaxPooling1D, LSTM, Dense,
        Dropout, BatchNormalization, Input
    )

    model = Sequential([
        Input(shape=input_shape),

        # CNN Block 1 - extract local patterns (single steps, arm movements)
        Conv1D(filters=64, kernel_size=5, activation="relu", padding="same"),
        BatchNormalization(),
        Dropout(0.2),

        # CNN Block 2 - higher-level patterns (full gait cycles)
        Conv1D(filters=128, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=4),   # 128 timesteps -> 32 timesteps
        Dropout(0.2),

        # LSTM - learn temporal relationships on compressed sequence
        LSTM(64, return_sequences=False),
        BatchNormalization(),
        Dropout(0.3),

        # Classification head
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(n_classes, activation="softmax"),
    ])

    return model


# ── Train ─────────────────────────────────────────────────────────────────────

def train_lstm():
    tf = check_tensorflow()

    from tensorflow.keras.optimizers import Adam # pyright: ignore[reportMissingModuleSource]
    from tensorflow.keras.callbacks import ( # pyright: ignore[reportMissingModuleSource]
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    )
    from tensorflow.keras.utils import to_categorical # pyright: ignore[reportMissingImports]
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import classification_report

    # 1. Load
    X, y        = load_data()
    n_classes   = len(np.unique(y))
    input_shape = (X.shape[1], X.shape[2])  # (128, 3)

    # 2. Split - same random_state=42 as RF for fair comparison
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")

    # 3. One-hot encode labels
    y_train_cat = to_categorical(y_train, n_classes)
    y_test_cat  = to_categorical(y_test,  n_classes)

    # 4. Class weights for imbalance
    classes   = np.unique(y_train)
    weights   = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes.tolist(), weights.tolist()))

    # 5. Build model
    print(f"\n── Building CNN-LSTM Model ──")
    model = build_cnn_lstm(input_shape, n_classes)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    total_params = model.count_params()
    print(f"\nTotal parameters : {total_params:,}")
    print(f"BiLSTM had       : 327,514 params (~4 hrs)")
    print(f"CNN-LSTM has     : {total_params:,} params (~25 min)")

    # 6. Callbacks
    checkpoint_path = os.path.join(MODELS_DIR, "lstm_best.keras")
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # 7. Train
    print(f"\n── Training CNN-LSTM ({n_classes} classes, {len(X_train)} samples) ──")
    print(f"Each epoch ~60-90s | Stops automatically after 8 no-improve epochs\n")

    history = model.fit(
        X_train, y_train_cat,
        epochs=50,
        batch_size=256,
        validation_split=0.15,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # 8. Evaluate
    print("\n── Evaluating on Test Set ──")
    test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)

    y_pred      = np.argmax(model.predict(X_test, verbose=0), axis=1)
    encoder     = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    class_names = list(encoder.classes_)

    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # 9. Save model and history
    lstm_path    = os.path.join(MODELS_DIR, "lstm_model.keras")
    history_path = os.path.join(DATA_DIR,   "lstm_history.npy")

    model.save(lstm_path)
    np.save(history_path, history.history)

    # 10. Final summary
    print(f"\n{'='*55}")
    print(f"✅ CNN-LSTM TRAINING COMPLETE")
    print(f"{'='*55}")
    print(f"  Test Accuracy    -> {test_acc*100:.2f}%")
    print(f"  Test Loss        -> {test_loss:.4f}")
    print(f"  Epochs trained   -> {len(history.history['loss'])}")
    print(f"  Model saved      -> models/lstm_model.keras")
    print(f"\n── Model Comparison ──────────────────────────")
    print(f"  Random Forest    -> 88.87%")
    print(f"  CNN-LSTM         -> {test_acc*100:.2f}%")
    print(f"  Improvement      -> {(test_acc - 0.8887)*100:+.2f}%")
    print(f"{'='*55}")

    return model, history, test_acc


if __name__ == "__main__":
    train_lstm()