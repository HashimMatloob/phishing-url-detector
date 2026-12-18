"""Multi-run evaluation, permutation importance, and model saving."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.models import ModelTrainer
from src.plots import (
    plot_confusion_matrices,
    plot_feature_importance,
    plot_model_comparison,
)


class Evaluator:
    """Evaluate all three models over 5 seeds, save charts, and persist artifacts."""

    def __init__(self, trainer=None, seeds=(0, 1, 2, 3, 4)):
        """Initialize evaluator with a ModelTrainer and a list of random seeds."""
        self.trainer = trainer or ModelTrainer()
        self.seeds = list(seeds)

    def run_five_seeds(self, X, y):
        """Train and evaluate all models across each seed, returning per-run & summary."""
        all_runs = []
        last_cms = None
        last_models = None
        last_scaler = None
        last_split = None

        for seed in self.seeds:
            run_df, cms, trained_models, fitted_scaler = (
                self.trainer.train_and_evaluate_once(X, y, random_state=seed)
            )
            run_df["seed"] = seed
            all_runs.append(run_df)

            last_cms = cms
            last_models = trained_models
            last_scaler = fitted_scaler

        _, last_X_test_s, _, last_y_test, _ = self.trainer.split_and_scale(
            X, y, random_state=self.seeds[-1]
        )
        last_split = (last_X_test_s, last_y_test)

        per_run_df = pd.concat(all_runs, ignore_index=True)

        metrics = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "train_time_s",
            "predict_time_s",
        ]
        summary_rows = []
        for model_name in ["Naive Bayes", "kNN", "MLP"]:
            sub = per_run_df[per_run_df["model"] == model_name]
            row = {"model": model_name}
            for m in metrics:
                row[f"{m}_mean"] = float(np.mean(sub[m]))
                row[f"{m}_std"] = float(np.std(sub[m], ddof=1))
            summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows)
        return per_run_df, summary_df, last_cms, last_models, last_scaler, last_split

    def compute_feature_importance(self, model, X_test_s, y_test):
        """Compute permutation importance (F1 drop) for the selected best model."""
        perm = permutation_importance(
            model,
            X_test_s,
            y_test,
            scoring="f1",
            n_repeats=5,
            random_state=42,
        )
        return pd.DataFrame(
            {
                "feature": self.trainer.feature_names,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        ).sort_values("importance_mean", ascending=False)

    def save_artifacts(
        self,
        models,
        scaler,
        best_model_name,
        features_path=Path("data") / "features.csv",
        models_dir=Path("models"),
    ):
        """Save scaler, trained models, feature order, and class feature averages."""
        models_dir = Path(models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)

        full_df = pd.read_csv(features_path)
        class_means_df = full_df.groupby("is_phishing")[self.trainer.feature_names].mean()

        joblib.dump(scaler, models_dir / "scaler.joblib")
        joblib.dump(models["Naive Bayes"], models_dir / "naive_bayes.joblib")
        joblib.dump(models["kNN"], models_dir / "knn.joblib")
        joblib.dump(models["MLP"], models_dir / "mlp.joblib")
        joblib.dump(self.trainer.feature_names, models_dir / "feature_names.joblib")
        joblib.dump(best_model_name, models_dir / "best_model_name.joblib")
        joblib.dump(class_means_df, models_dir / "class_feature_means.joblib")

        return models_dir


def format_summary_table(summary_df):
    """Format mean +/- std columns nicely for printing and CSV export."""
    formatted = []
    for _, r in summary_df.iterrows():
        formatted.append(
            {
                "Model": r["model"],
                "Accuracy": f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}",
                "Precision": f"{r['precision_mean']:.4f} ± {r['precision_std']:.4f}",
                "Recall": f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}",
                "F1": f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}",
                "Train (s)": f"{r['train_time_s_mean']:.3f} ± {r['train_time_s_std']:.3f}",
                "Predict (s)": f"{r['predict_time_s_mean']:.4f} ± {r['predict_time_s_std']:.4f}",
            }
        )
    return pd.DataFrame(formatted)


if __name__ == "__main__":
    evaluator = Evaluator()
    X, y = evaluator.trainer.load_sample()
    per_run_df, summary_df, cms, models, scaler, (X_test_s, y_test) = (
        evaluator.run_five_seeds(X, y)
    )

    formatted_df = format_summary_table(summary_df)
    print("\n5-Run Evaluation Summary (mean ± std across seeds 0..4):")
    print(formatted_df.to_string(index=False))

    plots_dir = Path("plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    per_run_df.to_csv(plots_dir / "phase5_per_run_results.csv", index=False)
    summary_df.to_csv(plots_dir / "phase5_results_raw.csv", index=False)
    formatted_df.to_csv(plots_dir / "phase5_results.csv", index=False)

    # Pick best model by highest mean recall, breaking ties with F1.
    best_row = summary_df.sort_values(
        by=["recall_mean", "f1_mean"], ascending=False
    ).iloc[0]
    best_model_name = best_row["model"]
    print(f"\nSelected best model: {best_model_name}")

    imp_df = evaluator.compute_feature_importance(
        models[best_model_name], X_test_s, y_test
    )
    print("\nTop Permutation Feature Importances:")
    print(imp_df.to_string(index=False))

    plot_model_comparison(summary_df)
    plot_confusion_matrices(cms)
    plot_feature_importance(imp_df)

    models_dir = evaluator.save_artifacts(models, scaler, best_model_name)
    print(f"\nSaved models and metadata to: {models_dir}")

    # Verify reload produces identical predictions.
    reloaded_scaler = joblib.load(models_dir / "scaler.joblib")
    reloaded_best = joblib.load(
        models_dir
        / (
            "mlp.joblib"
            if best_model_name == "MLP"
            else "knn.joblib"
            if best_model_name == "kNN"
            else "naive_bayes.joblib"
        )
    )
    sample_raw = X.iloc[:5]
    orig_preds = models[best_model_name].predict_proba(scaler.transform(sample_raw))
    reload_preds = reloaded_best.predict_proba(reloaded_scaler.transform(sample_raw))
    assert np.allclose(orig_preds, reload_preds), "Reloaded model mismatch!"
    print("Reload verification passed: identical predictions confirmed.")
