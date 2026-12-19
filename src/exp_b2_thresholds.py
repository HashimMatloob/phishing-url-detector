"""Step 1 (Experiment B2): Tune probability thresholds on the 8k validation split only."""

from pathlib import Path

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

from src.exp_b2_splits import load_exp_b2_indices, scale_train_val
from src.features import URLFeatureExtractor
from src.models import ModelTrainer


THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


def sweep_thresholds_for_model(model_name, y_val, phish_probs, thresholds=THRESHOLDS):
    """Evaluate precision, recall, and F1 across every candidate threshold."""
    rows = []
    for thr in thresholds:
        y_pred = (phish_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "model": model_name,
                "threshold": thr,
                "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
                "precision": round(
                    float(precision_score(y_val, y_pred, pos_label=1, zero_division=0)), 4
                ),
                "recall": round(
                    float(recall_score(y_val, y_pred, pos_label=1, zero_division=0)), 4
                ),
                "f1": round(
                    float(f1_score(y_val, y_pred, pos_label=1, zero_division=0)), 4
                ),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )
    return pd.DataFrame(rows)


def plot_threshold_curve(model_df, model_name, best_thr, output_path):
    """Plot precision, recall, and F1 vs threshold for one model."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150)
    ax.plot(model_df["threshold"], model_df["precision"], marker="o", label="Precision", color="#4c72b0")
    ax.plot(model_df["threshold"], model_df["recall"], marker="s", label="Recall", color="#dd8452")
    ax.plot(model_df["threshold"], model_df["f1"], marker="^", linewidth=2.2, label="F1 Score", color="#55a868")

    ax.axvline(0.50, color="#666666", linestyle="--", linewidth=1.2, label="Default (0.50)")
    ax.axvline(best_thr, color="#c44e52", linestyle="-.", linewidth=1.5, label=f"Best F1 ({best_thr:.2f})")

    ax.set_xticks(model_df["threshold"])
    ax.set_xticklabels([f"{t:.2f}" for t in model_df["threshold"]], rotation=45, fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Phishing Probability Threshold")
    ax.set_ylabel("Validation Score")
    ax.set_title(f"Step 1 Validation Threshold Sweep — {model_name}")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="both", linestyle="--", alpha=0.3)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_step1(results_dir=Path("results"), split_seed=0):
    """Train NB, kNN, and MLP on 32k train and sweep thresholds on 8k validation."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load 32k train and 8k val only; test_df is intentionally ignored here.
    train_df, val_df, _ = load_exp_b2_indices(split_seed=split_seed)
    feature_cols = list(URLFeatureExtractor.HOST_FEATURE_NAMES)

    X_train_s, X_val_s, _ = scale_train_val(train_df[feature_cols], val_df[feature_cols])
    y_train = train_df["is_phishing"].to_numpy()
    y_val = val_df["is_phishing"].to_numpy()

    trainer = ModelTrainer(feature_names=feature_cols)
    models = trainer.build_models(random_state=split_seed)

    all_sweep_dfs = []
    summary_rows = []

    file_slugs = {
        "Naive Bayes": "naive_bayes",
        "kNN": "knn",
        "MLP": "mlp",
    }

    for model_name, model in models.items():
        model.fit(X_train_s, y_train)
        # Take probability column for class 1 (phishing).
        class1_idx = list(model.classes_).index(1)
        phish_probs = model.predict_proba(X_val_s)[:, class1_idx]
        distinct_probs = int(len(np.unique(np.round(phish_probs, 6))))

        model_df = sweep_thresholds_for_model(model_name, y_val, phish_probs)
        all_sweep_dfs.append(model_df)

        row_at_05 = model_df[model_df["threshold"] == 0.50].iloc[0]
        # Pick highest validation F1; on exact ties prefer threshold closest to 0.50.
        best_row = model_df.assign(dist_from_half=(model_df["threshold"] - 0.50).abs()).sort_values(
            by=["f1", "recall", "dist_from_half"], ascending=[False, False, True]
        ).iloc[0]

        chart_path = plot_threshold_curve(
            model_df,
            model_name,
            best_row["threshold"],
            results_dir / f"exp_b2_thresholds_{file_slugs[model_name]}.png",
        )

        summary_rows.append(
            {
                "model": model_name,
                "distinct_prob_values": distinct_probs,
                "f1_at_0_50": float(row_at_05["f1"]),
                "precision_at_0_50": float(row_at_05["precision"]),
                "recall_at_0_50": float(row_at_05["recall"]),
                "best_threshold": float(best_row["threshold"]),
                "best_f1": float(best_row["f1"]),
                "precision_at_best": float(best_row["precision"]),
                "recall_at_best": float(best_row["recall"]),
                "f1_gain": round(float(best_row["f1"] - row_at_05["f1"]), 4),
                "chart": str(chart_path),
            }
        )

    full_sweep_df = pd.concat(all_sweep_dfs, ignore_index=True)
    full_sweep_df.to_csv(results_dir / "exp_b2_thresholds.csv", index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "exp_b2_thresholds_summary.csv", index=False)
    return full_sweep_df, summary_df


def main():
    full_sweep_df, summary_df = run_step1()

    print("=== Step 1: Validation Threshold Summary (32k train / 8k val, seed 0) ===")
    print(
        summary_df[
            [
                "model",
                "distinct_prob_values",
                "f1_at_0_50",
                "best_threshold",
                "best_f1",
                "precision_at_best",
                "recall_at_best",
                "f1_gain",
            ]
        ].to_string(index=False)
    )
    print("\nSaved full sweep table to: results/exp_b2_thresholds.csv")
    print("Saved summary to: results/exp_b2_thresholds_summary.csv")
    for _, r in summary_df.iterrows():
        print(f"Saved chart ({r['model']}): {r['chart']}")


if __name__ == "__main__":
    main()
