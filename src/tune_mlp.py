"""Validate and tune MLP versions on a carved validation split, then run 5-seed test evaluation."""

import argparse
from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.features import URLFeatureExtractor
from src.models import ModelTrainer


# Six single-change MLP versions built step by step from Train F1 vs Validation F1 diagnostics.
MLP_VERSIONS = [
    {
        "version": "V1 (Baseline Defaults)",
        "change": "Library defaults: (100,), alpha=0.0001, lr=0.001, max_iter=200",
        "params": {},
    },
    {
        "version": "V2 (Capacity +)",
        "change": "hidden_layer_sizes: (100,) -> (128, 64)",
        "params": {"hidden_layer_sizes": (128, 64)},
    },
    {
        "version": "V3 (Capacity 2-layer med)",
        "change": "hidden_layer_sizes: (100,) -> (64, 32)",
        "params": {"hidden_layer_sizes": (64, 32)},
    },
    {
        "version": "V4 (Alpha +)",
        "change": "From V2, alpha: 0.0001 -> 0.001",
        "params": {"hidden_layer_sizes": (128, 64), "alpha": 0.001},
    },
    {
        "version": "V5 (LR +)",
        "change": "From V2, learning_rate_init: 0.001 -> 0.003",
        "params": {"hidden_layer_sizes": (128, 64), "learning_rate_init": 0.003},
    },
    {
        "version": "V6 (LR -)",
        "change": "From V2, learning_rate_init: 0.001 -> 0.0005",
        "params": {"hidden_layer_sizes": (128, 64), "learning_rate_init": 0.0005},
    },
]


def load_train_val_split(
    features_path=Path("data") / "features_exp_b.csv",
    random_state=42,
):
    """Hold out 20% test split untouched, then carve 20% validation from training data."""
    trainer = ModelTrainer(feature_names=URLFeatureExtractor.HOST_FEATURE_NAMES)
    X, y = trainer.load_sample(features_path=features_path)

    # Keep the 20% test split completely untouched during validation tuning.
    X_train_full, _, y_train_full, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    # Carve 20% validation out of the 40,000 training rows (32,000 train_sub / 8,000 val).
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        stratify=y_train_full,
        random_state=random_state,
    )

    # Fit scaler strictly on train_sub so validation never leaks into scaling statistics.
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    return X_tr_scaled, X_val_scaled, y_tr, y_val


def run_validation_versions(results_dir=Path("results"), random_state=42):
    """Train V1..V6 on train_sub, score on both train_sub and val, and save CSV + PNG."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    X_tr_s, X_val_s, y_tr, y_val = load_train_val_split(random_state=random_state)
    rows = []

    for spec in MLP_VERSIONS:
        clf = MLPClassifier(random_state=random_state, **spec["params"])
        t0 = time.perf_counter()
        clf.fit(X_tr_s, y_tr)
        train_time_s = time.perf_counter() - t0

        tr_pred = clf.predict(X_tr_s)
        val_pred = clf.predict(X_val_s)

        train_f1 = float(f1_score(y_tr, tr_pred, pos_label=1))
        val_f1 = float(f1_score(y_val, val_pred, pos_label=1))

        row = {
            "version": spec["version"],
            "change": spec["change"],
            "n_iter": int(clf.n_iter_),
            "train_time_s": round(train_time_s, 3),
            "train_f1": round(train_f1, 4),
            "val_f1": round(val_f1, 4),
            "f1_gap": round(train_f1 - val_f1, 4),
            "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
            "val_precision": round(float(precision_score(y_val, val_pred, pos_label=1)), 4),
            "val_recall": round(float(recall_score(y_val, val_pred, pos_label=1)), 4),
        }
        rows.append(row)
        print(
            f"{row['version']}: Train F1={row['train_f1']:.4f}, Val F1={row['val_f1']:.4f}, "
            f"Gap={row['f1_gap']:.4f}, Val Recall={row['val_recall']:.4f}, Time={row['train_time_s']:.2f}s"
        )

    val_df = pd.DataFrame(rows)
    val_df.to_csv(results_dir / "mlp_tuning_validation.csv", index=False)
    plot_train_vs_val_f1(val_df, results_dir / "mlp_tuning_train_vs_val.png")
    return val_df


def plot_train_vs_val_f1(val_df, output_path):
    """Plot Train F1 vs Validation F1 across the 6 MLP tuning versions."""
    x = np.arange(len(val_df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    b1 = ax.bar(x - width / 2, val_df["train_f1"], width, label="Train F1", color="#4c72b0")
    b2 = ax.bar(x + width / 2, val_df["val_f1"], width, label="Validation F1", color="#55a868")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.0008,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(val_df["version"], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0.70, 0.74)
    ax.set_ylabel("Phishing-Class F1 Score")
    ax.set_title("MLP Tuning on Carved Validation Set: Train F1 vs. Validation F1")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_five_seed_comparison(
    baseline_params,
    chosen_params,
    chosen_label="Tuned V6 (128, 64, lr=0.0005)",
    results_dir=Path("results"),
    models_dir=Path("models") / "exp_b",
    swap_if_better=False,
):
    """Run 5-seed test evaluation (seeds 0..4) for Baseline vs Chosen MLP only."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(models_dir)

    trainer = ModelTrainer(feature_names=URLFeatureExtractor.HOST_FEATURE_NAMES)
    X, y = trainer.load_sample(features_path=Path("data") / "features_exp_b.csv")
    seeds = [0, 1, 2, 3, 4]

    candidates = [
        ("V1 Baseline (Defaults)", baseline_params),
        (chosen_label, chosen_params),
    ]

    per_seed_rows = []
    last_seed_models = {}

    for label, params in candidates:
        for seed in seeds:
            X_train_s, X_test_s, y_train, y_test, _ = trainer.split_and_scale(
                X, y, random_state=seed
            )
            clf = MLPClassifier(random_state=seed, **params)

            t0 = time.perf_counter()
            clf.fit(X_train_s, y_train)
            train_time_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = clf.predict(X_test_s)
            predict_time_s = time.perf_counter() - t1

            per_seed_rows.append(
                {
                    "version": label,
                    "seed": seed,
                    "accuracy": float(accuracy_score(y_test, y_pred)),
                    "precision": float(precision_score(y_test, y_pred, pos_label=1)),
                    "recall": float(recall_score(y_test, y_pred, pos_label=1)),
                    "f1": float(f1_score(y_test, y_pred, pos_label=1)),
                    "train_time_s": train_time_s,
                    "predict_time_s": predict_time_s,
                }
            )
            if seed == seeds[-1]:
                last_seed_models[label] = clf

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(results_dir / "mlp_tuning_5run_per_seed.csv", index=False)

    metrics = ["accuracy", "precision", "recall", "f1", "train_time_s", "predict_time_s"]
    summary_rows = []
    for label, _ in candidates:
        sub = per_seed_df[per_seed_df["version"] == label]
        row = {"version": label}
        for m in metrics:
            row[f"{m}_mean"] = float(np.mean(sub[m]))
            row[f"{m}_std"] = float(np.std(sub[m], ddof=1))
        summary_rows.append(row)

    raw_summary_df = pd.DataFrame(summary_rows)
    formatted_df = pd.DataFrame(
        [
            {
                "Version": r["version"],
                "Accuracy": f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}",
                "Precision": f"{r['precision_mean']:.4f} ± {r['precision_std']:.4f}",
                "Recall": f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}",
                "F1": f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}",
                "Train (s)": f"{r['train_time_s_mean']:.3f} ± {r['train_time_s_std']:.3f}",
            }
            for _, r in raw_summary_df.iterrows()
        ]
    )
    formatted_df.to_csv(results_dir / "mlp_tuning_5run_comparison.csv", index=False)

    print("\n=== 5-Run Test Evaluation (Seeds 0..4): Baseline vs. Chosen Version ===")
    print(formatted_df.to_string(index=False))

    base_f1 = raw_summary_df.iloc[0]["f1_mean"]
    chosen_f1 = raw_summary_df.iloc[1]["f1_mean"]
    if swap_if_better and chosen_f1 > base_f1:
        # Train/save using seed=4, which matches the saved scaler.joblib in models/exp_b/.
        joblib.dump(last_seed_models[chosen_label], models_dir / "mlp.joblib")
        print(
            f"\nChosen version beat baseline on 5-run mean F1 ({chosen_f1:.4f} > {base_f1:.4f}). "
            f"Swapped {models_dir / 'mlp.joblib'}."
        )
    elif chosen_f1 <= base_f1:
        print(
            f"\nChosen version did NOT beat baseline on 5-run mean F1 "
            f"({chosen_f1:.4f} <= {base_f1:.4f}). Keeping existing model."
        )

    return per_seed_df, raw_summary_df, formatted_df


def main():
    parser = argparse.ArgumentParser(description="Validate & evaluate MLP versions.")
    parser.add_argument("--stage", choices=["val", "test5", "all"], default="all")
    parser.add_argument("--swap", action="store_true", help="Swap mlp.joblib if chosen > baseline.")
    args = parser.parse_args()

    if args.stage in ("val", "all"):
        run_validation_versions()
    if args.stage in ("test5", "all"):
        run_five_seed_comparison(
            baseline_params=MLP_VERSIONS[0]["params"],
            chosen_params=MLP_VERSIONS[-1]["params"],
            chosen_label=MLP_VERSIONS[-1]["version"],
            swap_if_better=args.swap,
        )


if __name__ == "__main__":
    main()
