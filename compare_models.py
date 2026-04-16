# compare_models.py
"""
Generates a full comparison between Random Forest and LSTM:
- Accuracy, F1, per-class metrics
- Training time comparison
- Confusion matrices side by side
- Learning curve (LSTM only)
- Publication-ready comparison table

Run AFTER both train_model.py and train_lstm.py have completed.
"""

import os
import numpy as np
import joblib
import warnings
import time
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data", "processed")
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")
PLOTS_DIR   = os.path.join(DATA_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# ── Load Everything ───────────────────────────────────────────────────────────

def load_all():
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.models import load_model  # pyright: ignore[reportMissingModuleSource]

    print("Loading data and models...")

    X_feat = np.load(os.path.join(DATA_DIR, "X_features.npy"))  # RF features
    X_win  = np.load(os.path.join(DATA_DIR, "X_windows.npy"))   # LSTM windows
    y      = np.load(os.path.join(DATA_DIR, "y_encoded.npy"))

    rf_model   = joblib.load(os.path.join(MODELS_DIR, "activity_model.pkl"))
    lstm_model = load_model(os.path.join(MODELS_DIR, "lstm_model.keras"))
    encoder    = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))

    # Same split as training
    _, X_feat_test, _, y_test = train_test_split(
        X_feat, y, test_size=0.2, random_state=42, stratify=y
    )
    _, X_win_test, _, _ = train_test_split(
        X_win, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"✅ Loaded | Test samples: {len(y_test)}")
    return rf_model, lstm_model, X_feat_test, X_win_test, y_test, encoder


# ── Get Predictions ───────────────────────────────────────────────────────────

def get_predictions(rf_model, lstm_model, X_feat_test, X_win_test, y_test):
    from sklearn.metrics import classification_report, accuracy_score

    n_classes = len(np.unique(y_test))

    # Random Forest
    print("Running RF predictions...")
    t0       = time.time()
    rf_pred  = rf_model.predict(X_feat_test)
    rf_time  = time.time() - t0
    rf_acc   = accuracy_score(y_test, rf_pred)
    rf_report = classification_report(y_test, rf_pred, output_dict=True)

    # LSTM
    print("Running LSTM predictions...")
    t0        = time.time()
    lstm_proba = lstm_model.predict(X_win_test, verbose=0)
    lstm_pred  = np.argmax(lstm_proba, axis=1)
    lstm_time  = time.time() - t0
    lstm_acc   = accuracy_score(y_test, lstm_pred)
    lstm_report = classification_report(y_test, lstm_pred, output_dict=True)

    print(f"\nRF   → Accuracy: {rf_acc:.4f}  | Inference time: {rf_time:.2f}s")
    print(f"LSTM → Accuracy: {lstm_acc:.4f}  | Inference time: {lstm_time:.2f}s")

    return {
        "rf":   {"pred": rf_pred,   "acc": rf_acc,   "time": rf_time,   "report": rf_report},
        "lstm": {"pred": lstm_pred, "acc": lstm_acc, "time": lstm_time, "report": lstm_report},
    }


# ── Plot 1: Side-by-side Confusion Matrices ───────────────────────────────────

def plot_confusion_matrices(y_test, results, class_names):
    from sklearn.metrics import confusion_matrix
    print("Generating confusion matrix comparison...")

    fig, axes = plt.subplots(1, 2, figsize=(28, 12))

    for ax, (model_name, label) in zip(axes, [("rf", "Random Forest"), ("lstm", "LSTM")]):
        cm      = confusion_matrix(y_test, results[model_name]["pred"])
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

        sns.heatmap(
            cm_norm, annot=True, fmt=".0f", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.3, ax=ax, cbar=True,
        )
        acc = results[model_name]["acc"]
        ax.set_title(f"{label}\nAccuracy: {acc*100:.2f}%", fontsize=14, fontweight="bold")
        ax.set_ylabel("True Label", fontsize=11)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", rotation=0,  labelsize=8)

    plt.suptitle("Model Comparison — Confusion Matrices (%)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "comparison_confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ── Plot 2: Per-class F1 Comparison Bar Chart ─────────────────────────────────

def plot_f1_comparison(y_test, results, class_names):
    print("Generating F1 comparison chart...")

    n = len(class_names)
    rf_f1   = [results["rf"]["report"][str(i)]["f1-score"]   for i in range(n)]
    lstm_f1 = [results["lstm"]["report"][str(i)]["f1-score"] for i in range(n)]

    x     = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(18, 8))
    bars1 = ax.bar(x - width/2, rf_f1,   width, label="Random Forest", color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + width/2, lstm_f1, width, label="LSTM",          color="#e74c3c", alpha=0.85)

    ax.axhline(y=0.90, color="green",  linestyle="--", alpha=0.5, linewidth=1.5, label="0.90 target")
    ax.axhline(y=0.85, color="orange", linestyle="--", alpha=0.5, linewidth=1.5, label="0.85 threshold")

    ax.set_xlabel("Activity Class", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Per-Class F1 Score: Random Forest vs LSTM", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "comparison_f1_scores.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ── Plot 3: LSTM Learning Curve ───────────────────────────────────────────────

def plot_learning_curve():
    history_path = os.path.join(DATA_DIR, "lstm_history.npy")
    if not os.path.exists(history_path):
        print("⚠️  LSTM history not found, skipping learning curve.")
        return

    print("Generating LSTM learning curve...")
    history = np.load(history_path, allow_pickle=True).item()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history["accuracy"],     label="Train Accuracy", color="#3498db")
    axes[0].plot(history["val_accuracy"], label="Val Accuracy",   color="#e74c3c")
    axes[0].axhline(y=0.8887, color="gray", linestyle="--",
                    alpha=0.7, label="RF Baseline (88.87%)")
    axes[0].set_title("LSTM Training Accuracy", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history["loss"],     label="Train Loss", color="#3498db")
    axes[1].plot(history["val_loss"], label="Val Loss",   color="#e74c3c")
    axes[1].set_title("LSTM Training Loss", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "lstm_learning_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ Saved: {path}")


# ── Plot 4: Overall Accuracy Bar ──────────────────────────────────────────────

def plot_accuracy_summary(results):
    print("Generating accuracy summary chart...")

    models   = ["Random Forest\n(Hand-crafted features)", "LSTM\n(Raw windows)"]
    accs     = [results["rf"]["acc"] * 100, results["lstm"]["acc"] * 100]
    colors   = ["#3498db", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(models, accs, color=colors, width=0.4, edgecolor="white", linewidth=1.5)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=14, fontweight="bold")

    ax.set_ylim(80, 100)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    improvement = accs[1] - accs[0]
    ax.annotate(f"+{improvement:.2f}% improvement",
                xy=(1, accs[1]), xytext=(0.5, accs[1] - 3),
                fontsize=11, color="darkgreen", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="darkgreen"))

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "accuracy_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ Saved: {path}")


# ── Print Research Paper Table ────────────────────────────────────────────────

def print_research_table(results, class_names):
    rf_r   = results["rf"]["report"]
    lstm_r = results["lstm"]["report"]

    print("\n" + "="*75)
    print("  RESEARCH PAPER — MODEL COMPARISON TABLE")
    print("="*75)
    print(f"{'Activity':<25} {'RF F1':>8} {'LSTM F1':>9} {'Δ F1':>8} {'Winner':>8}")
    print("-"*75)

    rf_wins, lstm_wins, ties = 0, 0, 0
    for i, name in enumerate(class_names):
        rf_f1   = rf_r[str(i)]["f1-score"]
        lstm_f1 = lstm_r[str(i)]["f1-score"]
        delta   = lstm_f1 - rf_f1
        if delta > 0.01:
            winner = "LSTM ✅"
            lstm_wins += 1
        elif delta < -0.01:
            winner = "RF ✅"
            rf_wins += 1
        else:
            winner = "Tie"
            ties += 1
        print(f"{name:<25} {rf_f1:>8.3f} {lstm_f1:>9.3f} {delta:>+8.3f} {winner:>8}")

    print("-"*75)
    print(f"{'Overall Accuracy':<25} "
          f"{results['rf']['acc']:>8.4f} "
          f"{results['lstm']['acc']:>9.4f} "
          f"{results['lstm']['acc']-results['rf']['acc']:>+8.4f}")
    print(f"{'Macro F1':<25} "
          f"{rf_r['macro avg']['f1-score']:>8.4f} "
          f"{lstm_r['macro avg']['f1-score']:>9.4f}")
    print("="*75)
    print(f"\nSummary: LSTM wins {lstm_wins}/26 classes | "
          f"RF wins {rf_wins}/26 | Ties: {ties}")
    print(f"Overall improvement: {(results['lstm']['acc']-results['rf']['acc'])*100:+.2f}%")


# ── Main ──────────────────────────────────────────────────────────────────────

def compare():
    rf_model, lstm_model, X_feat_test, X_win_test, y_test, encoder = load_all()
    class_names = list(encoder.classes_)

    results = get_predictions(rf_model, lstm_model, X_feat_test, X_win_test, y_test)

    print_research_table(results, class_names)

    plot_accuracy_summary(results)
    plot_confusion_matrices(y_test, results, class_names)
    plot_f1_comparison(y_test, results, class_names)
    plot_learning_curve()

    print(f"\n{'='*50}")
    print(f"✅ COMPARISON COMPLETE")
    print(f"   Plots saved to: data/processed/plots/")
    print(f"   comparison_confusion_matrices.png")
    print(f"   comparison_f1_scores.png")
    print(f"   accuracy_comparison.png")
    print(f"   lstm_learning_curve.png")
    print(f"{'='*50}")


if __name__ == "__main__":
    compare()