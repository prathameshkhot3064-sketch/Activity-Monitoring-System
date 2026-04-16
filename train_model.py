# train_model.py
import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data", "processed")
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ── Load Data ─────────────────────────────────────────────────────────────────

def load_data():
    X_path = os.path.join(DATA_DIR, "X_features.npy")
    y_path = os.path.join(DATA_DIR, "y_encoded.npy")

    print(f"Loading features from {DATA_DIR}...")
    X = np.load(X_path)
    y = np.load(y_path)
    print(f"X: {X.shape} | y: {y.shape}")
    print(f"Classes: {len(np.unique(y))} | Samples per class (min/max): "
          f"{np.bincount(y).min()} / {np.bincount(y).max()}")
    return X, y


# ── Activity Classifier — Random Forest ───────────────────────────────────────

def train_random_forest(X_train, y_train, X_test, y_test):
    print("\n── Training Activity Classifier (Random Forest) ──")

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, weights))

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=class_weight_dict,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"Random Forest Test Accuracy: {acc:.4f}")

    path = os.path.join(MODELS_DIR, "activity_model.pkl")
    joblib.dump(model, path)
    print(f"✅ Random Forest saved → models/activity_model.pkl")

    return model, acc, y_pred


# ── Activity Classifier — XGBoost ─────────────────────────────────────────────

def train_xgboost(X_train, y_train, X_test, y_test):
    print("\n── Training Activity Classifier (XGBoost) ──")

    # Compute sample weights for class imbalance
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    weight_map   = dict(zip(classes, weights))
    sample_weight = np.array([weight_map[label] for label in y_train])

    model = XGBClassifier(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
        tree_method="hist",     # fastest CPU method
        verbosity=1,
    )
    model.fit(
        X_train, y_train,
        sample_weight=sample_weight,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"XGBoost Test Accuracy: {acc:.4f}")

    path = os.path.join(MODELS_DIR, "xgb_model.pkl")
    joblib.dump(model, path)
    print(f"✅ XGBoost saved → models/xgb_model.pkl")

    return model, acc, y_pred


# ── Anomaly Detector ──────────────────────────────────────────────────────────

def train_anomaly_detector(X_train, y_train):
    print("\n── Training Anomaly Detector (Isolation Forest) ──")

    class_counts = np.bincount(y_train)
    median_count = np.median(class_counts[class_counts > 0])
    normal_mask  = np.isin(y_train, np.where(class_counts >= median_count * 0.3)[0])
    X_normal     = X_train[normal_mask]

    print(f"Training Isolation Forest on {len(X_normal)} normal samples...")

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_normal)

    path = os.path.join(MODELS_DIR, "anomaly_model.pkl")
    joblib.dump(iso, path)
    print(f"✅ Anomaly model saved → models/anomaly_model.pkl")

    return iso


# ── Full Training Pipeline ────────────────────────────────────────────────────

def train():
    # 1. Load
    X, y = load_data()

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")

    # 3. Train Random Forest
    rf_model,  rf_acc,  _ = train_random_forest(X_train, y_train, X_test, y_test)

    # 4. Train XGBoost
    xgb_model, xgb_acc, _ = train_xgboost(X_train, y_train, X_test, y_test)

    # 5. Train Anomaly Detector
    iso_forest = train_anomaly_detector(X_train, y_train)

    # 6. Pick best model for real-time use
    best_name = "XGBoost" if xgb_acc > rf_acc else "Random Forest"
    best_acc  = max(xgb_acc, rf_acc)

    # 7. Load encoder
    encoder_path = os.path.join(MODELS_DIR, "label_encoder.pkl")
    if os.path.exists(encoder_path):
        encoder = joblib.load(encoder_path)
        print(f"\nLabel encoder loaded: {list(encoder.classes_)}")

    # ── Final Summary ─────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("✅ TRAINING COMPLETE")
    print("="*55)
    print(f"  Random Forest Accuracy  → {rf_acc:.4f}  ({rf_acc*100:.2f}%)")
    print(f"  XGBoost Accuracy        → {xgb_acc:.4f}  ({xgb_acc*100:.2f}%)")
    print(f"  Best Model              → {best_name} ({best_acc*100:.2f}%)")
    print("-"*55)
    print(f"  Models saved:")
    print(f"    activity_model.pkl   → Random Forest")
    print(f"    xgb_model.pkl        → XGBoost")
    print(f"    anomaly_model.pkl    → Isolation Forest")
    print(f"    scaler.pkl           → StandardScaler")
    print(f"    label_encoder.pkl    → LabelEncoder")
    print("="*55)


if __name__ == "__main__":
    train()