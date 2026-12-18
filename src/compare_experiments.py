"""Step 5: Compare Experiment A (raw URL) and Experiment B (host-only) side by side."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data import load_realistic_test_urls
from src.features import URLFeatureExtractor


MODEL_FILE_MAP = {
    "Naive Bayes": "naive_bayes.joblib",
    "kNN": "knn.joblib",
    "MLP": "mlp.joblib",
}


def build_phiusiil_comparison_table(results_dir=Path("results")):
    """Combine Experiment A and B 5-run PhiUSIIL metrics into one table."""
    raw_a = pd.read_csv(results_dir / "exp_a_results_raw.csv")
    raw_a["experiment"] = "Exp A (Raw URL)"

    raw_b = pd.read_csv(results_dir / "exp_b_results_raw.csv")
    raw_b["experiment"] = "Exp B (Host-Only)"

    combined_raw = pd.concat([raw_a, raw_b], ignore_index=True)

    formatted_rows = []
    for _, row in combined_raw.iterrows():
        formatted_rows.append(
            {
                "Experiment": row["experiment"],
                "Model": row["model"],
                "Accuracy": f"{row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f}",
                "Precision": f"{row['precision_mean']:.4f} ± {row['precision_std']:.4f}",
                "Recall": f"{row['recall_mean']:.4f} ± {row['recall_std']:.4f}",
                "F1": f"{row['f1_mean']:.4f} ± {row['f1_std']:.4f}",
            }
        )

    formatted_df = pd.DataFrame(formatted_rows)
    formatted_df.to_csv(results_dir / "comparison_phiusiil.csv", index=False)
    return combined_raw, formatted_df


def plot_phiusiil_comparison(combined_raw, output_path):
    """Plot Exp A vs Exp B 5-run mean +/- std bar charts side by side."""
    metrics = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    experiments = ["Exp A (Raw URL)", "Exp B (Host-Only)"]
    models = ["Naive Bayes", "kNN", "MLP"]
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    x = np.arange(len(metrics))
    width = 0.25

    for ax, exp_name in zip(axes, experiments):
        sub = combined_raw[combined_raw["experiment"] == exp_name]
        for idx, model_name in enumerate(models):
            row = sub[sub["model"] == model_name].iloc[0]
            means = [row[f"{m}_mean"] for m in metrics]
            stds = [row[f"{m}_std"] for m in metrics]
            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset,
                means,
                width,
                yerr=stds,
                capsize=3,
                label=model_name,
                color=colors[idx],
            )
            for bar, val in zip(bars, means):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.012,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_title(exp_name)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0.3, 1.09)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right")

    axes[0].set_ylabel("PhiUSIIL 5-Run Score (mean ± std)")
    fig.suptitle("PhiUSIIL Test Split: Experiment A vs. Experiment B", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_experiment_on_realistic(
    exp_label,
    models_dir,
    test_df,
    feature_df,
):
    """Score all 3 models from models_dir on the held-out realistic URL set."""
    scaler = joblib.load(models_dir / "scaler.joblib")
    feature_names = joblib.load(models_dir / "feature_names.joblib")

    X_scaled = scaler.transform(feature_df[feature_names])
    y_true = test_df["label"].values

    metric_rows = []
    confusion_matrices = {}
    misclassified_rows = []

    for model_name, filename in MODEL_FILE_MAP.items():
        model = joblib.load(models_dir / filename)
        y_pred = model.predict(X_scaled)
        y_prob = model.predict_proba(X_scaled)[:, 1]

        metric_rows.append(
            {
                "Experiment": exp_label,
                "Model": model_name,
                "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "Precision": round(
                    float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4
                ),
                "Recall": round(
                    float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4
                ),
                "F1": round(
                    float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4
                ),
            }
        )
        confusion_matrices[model_name] = confusion_matrix(y_true, y_pred, labels=[0, 1])

        for idx in range(len(test_df)):
            if int(y_pred[idx]) != int(y_true[idx]):
                misclassified_rows.append(
                    {
                        "experiment": exp_label,
                        "model": model_name,
                        "url": test_df.loc[idx, "url"],
                        "actual_label": int(y_true[idx]),
                        "predicted_label": int(y_pred[idx]),
                        "phishing_prob": round(float(y_prob[idx]), 4),
                        "note": test_df.loc[idx, "note"],
                    }
                )

    return metric_rows, confusion_matrices, misclassified_rows


def plot_realistic_metrics(realistic_df, output_path):
    """Plot Exp A vs Exp B metrics on the held-out realistic URL set."""
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    experiments = ["Exp A (Raw URL)", "Exp B (Host-Only)"]
    models = ["Naive Bayes", "kNN", "MLP"]
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    x = np.arange(len(metrics))
    width = 0.25

    for ax, exp_name in zip(axes, experiments):
        sub = realistic_df[realistic_df["Experiment"] == exp_name]
        for idx, model_name in enumerate(models):
            row = sub[sub["Model"] == model_name].iloc[0]
            vals = [row[m] for m in metrics]
            offset = (idx - 1) * width
            bars = ax.bar(x + offset, vals, width, label=model_name, color=colors[idx])
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.015,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_title(exp_name)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right")

    axes[0].set_ylabel("Realistic Test Set Score")
    fig.suptitle("Held-Out Realistic URLs: Experiment A vs. Experiment B", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_realistic_confusion_matrices(cms_a, cms_b, output_path):
    """Plot a 2x3 grid of confusion matrices for Exp A (top) and Exp B (bottom)."""
    models = ["Naive Bayes", "kNN", "MLP"]
    rows_info = [("Exp A", cms_a), ("Exp B", cms_b)]
    labels = ["Legit (0)", "Phish (1)"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for row_idx, (exp_name, cms) in enumerate(rows_info):
        for col_idx, model_name in enumerate(models):
            ax = axes[row_idx, col_idx]
            cm = cms[model_name]
            ax.imshow(cm, cmap="Blues")
            ax.set_title(f"{exp_name} — {model_name}")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_yticklabels(labels, fontsize=9)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

            thresh = cm.max() / 2.0
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        f"{int(cm[i, j])}",
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=12,
                        fontweight="bold",
                    )

    fig.suptitle("Realistic Test Set Confusion Matrices (25 Legit + 20 Phish)", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. PhiUSIIL 5-run comparison
    combined_raw, phiusiil_table = build_phiusiil_comparison_table(results_dir)
    print("=== PhiUSIIL Test Split (5-Run Mean ± Std) ===")
    print(phiusiil_table.to_string(index=False))
    plot_phiusiil_comparison(combined_raw, results_dir / "comparison_phiusiil.png")

    # 2. Held-out realistic URL set comparison
    test_df = load_realistic_test_urls()
    extractor = URLFeatureExtractor()

    feat_a_df = extractor.extract_dataframe(test_df["url"])
    feat_b_df = extractor.extract_host_dataframe(test_df["url"])

    rows_a, cms_a, misc_a = evaluate_experiment_on_realistic(
        "Exp A (Raw URL)", Path("models") / "exp_a", test_df, feat_a_df
    )
    rows_b, cms_b, misc_b = evaluate_experiment_on_realistic(
        "Exp B (Host-Only)", Path("models") / "exp_b", test_df, feat_b_df
    )

    realistic_df = pd.DataFrame(rows_a + rows_b)
    realistic_df.to_csv(results_dir / "comparison_realistic.csv", index=False)

    print(f"\n=== Held-Out Realistic Test Set ({len(test_df)} URLs) ===")
    print(realistic_df.to_string(index=False))

    misc_df = pd.DataFrame(misc_a + misc_b)
    misc_df.to_csv(results_dir / "comparison_realistic_misclassified.csv", index=False)
    print(f"\nMisclassified URLs ({len(misc_df)} total rows across A & B):")
    if len(misc_df) > 0:
        print(
            misc_df[
                ["experiment", "model", "actual_label", "predicted_label", "phishing_prob", "url"]
            ].to_string(index=False)
        )

    plot_realistic_metrics(realistic_df, results_dir / "comparison_realistic_metrics.png")
    plot_realistic_confusion_matrices(
        cms_a, cms_b, results_dir / "comparison_realistic_confusion_matrices.png"
    )
    print("\nSaved comparison CSVs and PNGs to results/")


if __name__ == "__main__":
    main()
