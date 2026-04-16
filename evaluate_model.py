# evaluate_model.py
import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data", "processed")
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")
PLOTS_DIR   = os.path.join(PROJECT_DIR, "data", "processed", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# ── Load Everything ───────────────────────────────────────────────────────────

def load_all():
    print("Loading saved data and models...")

    X         = np.load(os.path.join(DATA_DIR, "X_features.npy"))
    y         = np.load(os.path.join(DATA_DIR, "y_encoded.npy"))
    model     = joblib.load(os.path.join(MODELS_DIR, "activity_model.pkl"))
    iso       = joblib.load(os.path.join(MODELS_DIR, "anomaly_model.pkl"))
    encoder   = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))

    print(f"X: {X.shape} | y: {y.shape}")
    print(f"Classes: {list(encoder.classes_)}")
    return X, y, model, iso, encoder


# ── Plot 1: Confusion Matrix ──────────────────────────────────────────────────

def plot_confusion_matrix(y_test, y_pred, class_names):
    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(y_test, y_pred)

    # Normalize to percentages
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

    plt.figure(figsize=(18, 14))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
    )
    plt.title("Confusion Matrix (%)", fontsize=16, fontweight="bold")
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ Saved: {path}")


# ── Plot 2: Per-class F1 Bar Chart ────────────────────────────────────────────

def plot_per_class_f1(y_test, y_pred, class_names):
    print("Generating per-class F1 chart...")
    report = classification_report(y_test, y_pred, output_dict=True)

    f1_scores = [report[str(i)]["f1-score"] for i in range(len(class_names))]
    colors    = ["#2ecc71" if f >= 0.90 else "#e67e22" if f >= 0.80 else "#e74c3c"
                 for f in f1_scores]

    plt.figure(figsize=(14, 7))
    bars = plt.barh(class_names, f1_scores, color=colors)
    plt.axvline(x=0.90, color="green",  linestyle="--", alpha=0.5, label="0.90 target")
    plt.axvline(x=0.80, color="orange", linestyle="--", alpha=0.5, label="0.80 threshold")
    plt.xlabel("F1 Score", fontsize=12)
    plt.title("Per-Class F1 Score", fontsize=14, fontweight="bold")
    plt.xlim(0, 1.05)
    plt.legend()

    # Add value labels on bars
    for bar, score in zip(bars, f1_scores):
        plt.text(score + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{score:.2f}", va="center", fontsize=8)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "per_class_f1.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ Saved: {path}")


# ── Plot 3: Feature Importance ────────────────────────────────────────────────

def plot_feature_importance(model, top_n=20):
    print("Generating feature importance chart...")

    feature_names = [
        f"{ch}_{stat}"
        for ch in ["acc_x", "acc_y", "acc_z"]
        for stat in ["mean","std","var","max","min","range","median",
                     "rms","mad","skew","kurtosis","q25","q75",
                     "dom_freq","spec_energy","spec_entropy",
                     "band_0_5","band_5_15","band_15_25"]
    ] + ["corr_xy", "corr_xz", "corr_yz", "svm_mean", "svm_std", "svm_max"]

    importances = model.feature_importances_
    idx         = np.argsort(importances)[::-1][:top_n]
    top_names   = [feature_names[i] for i in idx]
    top_vals    = importances[idx]

    plt.figure(figsize=(12, 7))
    plt.barh(top_names[::-1], top_vals[::-1], color="steelblue")
    plt.xlabel("Importance", fontsize=12)
    plt.title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ Saved: {path}")


# ── Plot 4: Anomaly Score Distribution ───────────────────────────────────────

def plot_anomaly_scores(iso, X_test):
    print("Generating anomaly score distribution...")

    scores = iso.decision_function(X_test)

    plt.figure(figsize=(10, 5))
    plt.hist(scores, bins=80, color="steelblue", edgecolor="white", alpha=0.8)
    plt.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Anomaly threshold (0)")
    plt.xlabel("Anomaly Score", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Isolation Forest — Anomaly Score Distribution", fontsize=14, fontweight="bold")
    plt.legend()

    # Annotate regions
    plt.text(-0.25, plt.ylim()[1] * 0.8, "← Anomaly",  color="red",       fontsize=11)
    plt.text( 0.02, plt.ylim()[1] * 0.8, "Normal →",   color="green",      fontsize=11)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "anomaly_scores.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ Saved: {path}")


# ── Print Full Report ─────────────────────────────────────────────────────────

def print_report(y_test, y_pred, class_names, accuracy):
    print("\n" + "="*55)
    print("           EVALUATION REPORT")
    print("="*55)
    print(f"  Test Samples   : {len(y_test)}")
    print(f"  Test Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Total Classes  : {len(class_names)}")
    print("="*55)
    print("\nPer-Class Results:")
    print(f"{'Activity':<25} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 55)

    report = classification_report(y_test, y_pred, output_dict=True)
    for i, name in enumerate(class_names):
        r = report[str(i)]
        flag = "⚠️" if r["f1-score"] < 0.85 else "✅"
        print(f"{name:<25} {r['precision']:>10.2f} {r['recall']:>8.2f} "
              f"{r['f1-score']:>8.2f} {flag}")

    print("-" * 55)
    print(f"{'Macro Avg':<25} {report['macro avg']['precision']:>10.2f} "
          f"{report['macro avg']['recall']:>8.2f} "
          f"{report['macro avg']['f1-score']:>8.2f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate():
    # Load
    X, y, model, iso, encoder = load_all()
    class_names = list(encoder.classes_)

    # Same split as training (same random_state=42 guarantees same test set)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Predict
    print("\nRunning predictions...")
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Report
    print_report(y_test, y_pred, class_names, accuracy)

    # Plots
    plot_confusion_matrix(y_test, y_pred, class_names)
    plot_per_class_f1(y_test, y_pred, class_names)
    plot_feature_importance(model, top_n=20)
    plot_anomaly_scores(iso, X_test)

    print("\n" + "="*55)
    print("✅ EVALUATION COMPLETE")
    print(f"   All plots saved to: data/processed/plots/")
    print("="*55)


if __name__ == "__main__":
    evaluate()