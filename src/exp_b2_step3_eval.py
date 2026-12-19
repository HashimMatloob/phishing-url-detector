"""Step 3 (Experiment B2): Final 5-seed test evaluation & single realistic-set check."""

from pathlib import Path
import time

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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data import load_realistic_test_urls
from src.exp_b2_features import build_b1_dataframe, select_top_tlds
from src.features import URLFeatureExtractor
from src.models import ModelTrainer


# Validation-chosen thresholds from Step 1 / Step 2 B1 (never tuned on test/realistic).
BASELINE_THRESHOLDS = {"Naive Bayes": 0.50, "kNN": 0.50, "MLP": 0.50}
B1_THRESHOLDS = {"Naive Bayes": 0.05, "kNN": 0.50, "MLP": 0.30}


def load_50k_sample_with_hosts(features_path=Path("data") / "features_exp_b.csv", sample_seed=42):
    """Load the exact same 50,000 stratified sample used across Experiment B / B2."""
    df = pd.read_csv(features_path)
    sample_df, _ = train_test_split(
        df,
        train_size=50000,
        stratify=df["is_phishing"],
        random_state=sample_seed,
    )
    return sample_df.reset_index(drop=True)


def run_five_seeds_comparison(sample_df, seeds=(0, 1, 2, 3, 4)):
    """Run seeds 0-4 on test split for (a) 9-feature baseline @0.5 and (b) B1 @tuned thresholds."""
    base_cols = list(URLFeatureExtractor.HOST_FEATURE_NAMES)
    trainer = ModelTrainer(feature_names=base_cols)

    per_seed_rows = []
    final_seed_artifacts = {}

    for seed in seeds:
        train_df, test_df = train_test_split(
            sample_df,
            test_size=0.2,
            stratify=sample_df["is_phishing"],
            random_state=seed,
        )
        y_train = train_df["is_phishing"].to_numpy()
        y_test = test_df["is_phishing"].to_numpy()

        # Select Top 20 TLDs strictly from this seed's training split (no test leakage).
        top20_tlds = select_top_tlds(train_df["normalized_host"], top_n=20)

        setups = [
            (
                "Baseline (9 feat @ 0.50)",
                train_df[base_cols].copy(),
                test_df[base_cols].copy(),
                BASELINE_THRESHOLDS,
                None,
            ),
            (
                "B1 (Top20 TLDs @ tuned thr)",
                build_b1_dataframe(train_df, top20_tlds),
                build_b1_dataframe(test_df, top20_tlds),
                B1_THRESHOLDS,
                top20_tlds,
            ),
        ]

        for exp_label, X_tr_df, X_te_df, thresholds_map, tld_list in setups:
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr_df)
            X_te_s = scaler.transform(X_te_df)

            models = trainer.build_models(random_state=seed)
            for model_name, model in models.items():
                t0 = time.perf_counter()
                model.fit(X_tr_s, y_train)
                train_time_s = time.perf_counter() - t0

                t1 = time.perf_counter()
                class1_idx = list(model.classes_).index(1)
                probs = model.predict_proba(X_te_s)[:, class1_idx]
                thr = thresholds_map[model_name]
                y_pred = (probs >= thr).astype(int)
                predict_time_s = time.perf_counter() - t1

                per_seed_rows.append(
                    {
                        "experiment": exp_label,
                        "model": model_name,
                        "seed": seed,
                        "threshold": thr,
                        "accuracy": float(accuracy_score(y_test, y_pred)),
                        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
                        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
                        "f1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
                        "train_time_s": train_time_s,
                        "predict_time_s": predict_time_s,
                    }
                )

            if seed == seeds[-1]:
                final_seed_artifacts[exp_label] = {
                    "models": models,
                    "scaler": scaler,
                    "feature_names": list(X_tr_df.columns),
                    "thresholds": thresholds_map,
                    "top20_tlds": tld_list,
                }

    per_seed_df = pd.DataFrame(per_seed_rows)

    summary_rows = []
    for exp_label in ("Baseline (9 feat @ 0.50)", "B1 (Top20 TLDs @ tuned thr)"):
        for model_name in ("Naive Bayes", "kNN", "MLP"):
            sub = per_seed_df[
                (per_seed_df["experiment"] == exp_label) & (per_seed_df["model"] == model_name)
            ]
            row = {
                "Experiment": exp_label,
                "Model": model_name,
                "Thr": float(sub["threshold"].iloc[0]),
            }
            for metric in ("accuracy", "precision", "recall", "f1"):
                m_val = float(np.mean(sub[metric]))
                s_val = float(np.std(sub[metric], ddof=1))
                row[f"{metric}_mean"] = m_val
                row[f"{metric}_std"] = s_val
                row[metric.capitalize()] = f"{m_val:.4f} ± {s_val:.4f}"
            row["Train (s)"] = f"{np.mean(sub['train_time_s']):.3f} ± {np.std(sub['train_time_s'], ddof=1):.3f}"
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    return per_seed_df, summary_df, final_seed_artifacts


def plot_five_run_comparison(summary_df, output_path):
    """Grouped bar chart with std error bars comparing Baseline vs B1 on PhiUSIIL (5 runs)."""
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    experiments = ["Baseline (9 feat @ 0.50)", "B1 (Top20 TLDs @ tuned thr)"]
    models = ["Naive Bayes", "kNN", "MLP"]
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    x = np.arange(len(metrics))
    width = 0.25

    for ax, exp_name in zip(axes, experiments):
        sub = summary_df[summary_df["Experiment"] == exp_name]
        for idx, model_name in enumerate(models):
            row = sub[sub["Model"] == model_name].iloc[0]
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
                    val + 0.015,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_title(exp_name)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.25, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right")

    axes[0].set_ylabel("PhiUSIIL 5-Run Test Score (mean ± std)")
    fig.suptitle("Step 3: PhiUSIIL 5-Run Test Split — Baseline (9 feat @0.50) vs. B1 (Top20 TLDs @ Tuned Thr)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def score_realistic_once(final_seed_artifacts):
    """Score the 45-URL realistic set ONCE for both Baseline and B1 (no further tuning)."""
    test_df = load_realistic_test_urls()
    extractor = URLFeatureExtractor()

    host_feat_df = extractor.extract_host_dataframe(test_df["url"])
    host_feat_df["normalized_host"] = [extractor.normalize_host(u) for u in test_df["url"]]
    y_true = test_df["is_phishing"].to_numpy() if "is_phishing" in test_df.columns else test_df["label"].to_numpy()

    summary_rows = []
    misclassified_rows = []
    cms = {}

    for exp_label, bundle in final_seed_artifacts.items():
        if bundle["top20_tlds"] is None:
            X_df = host_feat_df[bundle["feature_names"]].copy()
        else:
            X_df = build_b1_dataframe(host_feat_df, bundle["top20_tlds"])

        X_scaled = bundle["scaler"].transform(X_df)
        cms[exp_label] = {}

        for model_name, model in bundle["models"].items():
            class1_idx = list(model.classes_).index(1)
            probs = model.predict_proba(X_scaled)[:, class1_idx]
            thr = bundle["thresholds"][model_name]
            y_pred = (probs >= thr).astype(int)

            correct = int((y_pred == y_true).sum())
            total = len(y_true)
            cms[exp_label][model_name] = confusion_matrix(y_true, y_pred, labels=[0, 1])

            summary_rows.append(
                {
                    "Experiment": exp_label,
                    "Model": model_name,
                    "Threshold": thr,
                    "Correct": f"{correct}/{total}",
                    "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                    "Precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
                    "Recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
                    "F1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
                }
            )

            for idx, (actual, pred, prob) in enumerate(zip(y_true, y_pred, probs)):
                if int(actual) != int(pred):
                    misclassified_rows.append(
                        {
                            "experiment": exp_label,
                            "model": model_name,
                            "threshold": thr,
                            "actual_label": int(actual),
                            "predicted_label": int(pred),
                            "phishing_prob": round(float(prob), 4),
                            "url": test_df.loc[idx, "url"],
                            "note": test_df.loc[idx, "note"],
                        }
                    )

    return pd.DataFrame(summary_rows), pd.DataFrame(misclassified_rows), cms, len(test_df), int((y_true == 1).sum())


def plot_realistic_confusion_matrices(cms, output_path):
    """Plot confusion matrices (2 rows x 3 cols) for Baseline vs B1 on the realistic set."""
    experiments = ["Baseline (9 feat @ 0.50)", "B1 (Top20 TLDs @ tuned thr)"]
    models = ["Naive Bayes", "kNN", "MLP"]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    for r, exp_label in enumerate(experiments):
        for c, model_name in enumerate(models):
            ax = axes[r, c]
            cm = cms[exp_label][model_name]
            ax.imshow(cm, cmap="Blues")
            ax.set_title(f"{exp_label}\n{model_name}", fontsize=9.5)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Legit", "Pred Phish"], fontsize=8)
            ax.set_yticklabels(["True Legit", "True Phish"], fontsize=8)
            for i in range(2):
                for j in range(2):
                    val = cm[i, j]
                    color = "white" if val > cm.max() / 2 else "black"
                    ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.suptitle("Step 3: Realistic Test Set (45 URLs) Confusion Matrices", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    sample_df = load_50k_sample_with_hosts()
    per_seed_df, summary_df, final_seed_artifacts = run_five_seeds_comparison(sample_df)

    per_seed_df.to_csv(results_dir / "exp_b2_step3_5run_per_seed.csv", index=False)
    display_cols = ["Experiment", "Model", "Thr", "Accuracy", "Precision", "Recall", "F1", "Train (s)"]
    summary_df[display_cols].to_csv(results_dir / "exp_b2_step3_5run_summary.csv", index=False)

    plot_five_run_comparison(summary_df, results_dir / "exp_b2_step3_5run_comparison.png")

    print("=== Step 3a: PhiUSIIL 5-Run Test Evaluation (Seeds 0..4, mean ± std) ===")
    print(summary_df[display_cols].to_string(index=False))
    print("\nSeed 4 Top 20 TLDs (for B1):", final_seed_artifacts["B1 (Top20 TLDs @ tuned thr)"]["top20_tlds"])

    realistic_df, misc_df, cms, total_n, phish_n = score_realistic_once(final_seed_artifacts)
    realistic_df.to_csv(results_dir / "exp_b2_step3_realistic_summary.csv", index=False)
    misc_df.to_csv(results_dir / "exp_b2_step3_realistic_misclassified.csv", index=False)
    plot_realistic_confusion_matrices(cms, results_dir / "exp_b2_step3_realistic_cm.png")

    print(f"\n=== Step 3b: Realistic Held-Out Test Set ({total_n} URLs, {phish_n} phishing -> 1 URL = {100/phish_n:.1f} recall pts) ===")
    print(realistic_df.to_string(index=False))

    print(f"\n=== Confusion Matrices [[TN, FP], [FN, TP]] ===")
    for exp_label, model_cms in cms.items():
        print(f"\n{exp_label}:")
        for m_name, cm in model_cms.items():
            print(f"  {m_name}: {cm.tolist()}")

    print(f"\n=== Misclassified URLs ({len(misc_df)} rows across both experiments) ===")
    print(
        misc_df[
            ["experiment", "model", "actual_label", "predicted_label", "phishing_prob", "url"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
