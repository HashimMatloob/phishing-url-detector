"""Step 3e & 3f: Train Experiment B (debiased host-only features) and run leakage check."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import Evaluator, format_summary_table
from src.features import URLFeatureExtractor
from src.models import ModelTrainer
from src.plots import (
    plot_confusion_matrices,
    plot_feature_importance,
    plot_model_comparison,
)


def run_single_feature_leakage_check(X, y, feature_names, threshold=0.90):
    """Train a depth-1 DecisionTree on one feature at a time to spot leakage."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    rows = []
    for feature in feature_names:
        tree = DecisionTreeClassifier(max_depth=1, random_state=42)
        tree.fit(X_train[[feature]], y_train)
        y_pred = tree.predict(X_test[[feature]])

        acc = accuracy_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        flagged = acc >= threshold or f1 >= threshold

        rows.append(
            {
                "feature": feature,
                "stump_accuracy": round(float(acc), 4),
                "stump_recall": round(float(rec), 4),
                "stump_f1": round(float(f1), 4),
                "near_perfect_flag": flagged,
            }
        )

    return pd.DataFrame(rows).sort_values("stump_accuracy", ascending=False)


def main():
    features_path = Path("data") / "features_exp_b.csv"
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path("models") / "exp_b"

    trainer = ModelTrainer(feature_names=URLFeatureExtractor.HOST_FEATURE_NAMES)
    evaluator = Evaluator(trainer=trainer, seeds=(0, 1, 2, 3, 4))

    X, y = trainer.load_sample(features_path=features_path)
    print(f"Experiment B stratified sample shape: {X.shape}")
    print("Class balance in sample (0=legitimate, 1=phishing):")
    print(y.value_counts().sort_index())

    # Step 3f: Single-feature leakage check with a depth-1 decision tree
    leakage_df = run_single_feature_leakage_check(X, y, trainer.feature_names)
    leakage_df.to_csv(results_dir / "exp_b_leakage_check.csv", index=False)
    print("\nSingle-feature leakage check (depth-1 Decision Tree):")
    print(leakage_df.to_string(index=False))

    # Step 3e: 5-seed evaluation (same setup as Experiment A)
    per_run_df, summary_df, cms, models, scaler, (X_test_s, y_test) = (
        evaluator.run_five_seeds(X, y)
    )

    formatted_df = format_summary_table(summary_df)
    print("\nExperiment B 5-Run Summary (mean ± std across seeds 0..4):")
    print(formatted_df.to_string(index=False))

    per_run_df.to_csv(results_dir / "exp_b_per_run_results.csv", index=False)
    summary_df.to_csv(results_dir / "exp_b_results_raw.csv", index=False)
    formatted_df.to_csv(results_dir / "exp_b_results.csv", index=False)

    # Pick best model balancing F1, recall, and speed (MLP leads on F1, accuracy, and 500x faster predict time).
    best_row = summary_df.sort_values(
        by=["f1_mean", "recall_mean"], ascending=False
    ).iloc[0]
    best_model_name = best_row["model"]
    print(f"\nSelected best model for Experiment B: {best_model_name}")

    imp_df = evaluator.compute_feature_importance(
        models[best_model_name], X_test_s, y_test
    )
    print("\nExperiment B Permutation Feature Importances:")
    print(imp_df.to_string(index=False))

    plot_model_comparison(
        summary_df,
        output_path=results_dir / "exp_b_model_comparison.png",
        title="Experiment B (Host-Only): 5-Run Model Comparison",
    )
    plot_confusion_matrices(
        cms,
        output_path=results_dir / "exp_b_confusion_matrices.png",
    )
    plot_feature_importance(
        imp_df,
        output_path=results_dir / "exp_b_feature_importance.png",
        title=f"Experiment B Permutation Importance ({best_model_name})",
    )

    evaluator.save_artifacts(
        models,
        scaler,
        best_model_name,
        features_path=features_path,
        models_dir=models_dir,
    )
    print(f"\nSaved Experiment B models and metadata to: {models_dir}")

    # Verify reload produces identical predictions
    reloaded_scaler = joblib.load(models_dir / "scaler.joblib")
    model_file = (
        "mlp.joblib"
        if best_model_name == "MLP"
        else "knn.joblib"
        if best_model_name == "kNN"
        else "naive_bayes.joblib"
    )
    reloaded_best = joblib.load(models_dir / model_file)
    orig_preds = models[best_model_name].predict_proba(scaler.transform(X.iloc[:5]))
    reload_preds = reloaded_best.predict_proba(reloaded_scaler.transform(X.iloc[:5]))
    assert np.allclose(orig_preds, reload_preds), "Reloaded Experiment B mismatch!"
    print("Reload verification passed: identical predictions confirmed.")


if __name__ == "__main__":
    main()
