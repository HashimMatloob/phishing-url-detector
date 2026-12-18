"""Step 2: Freeze Experiment A models, scaler, and 5-run results into separate files."""

from pathlib import Path
import shutil

import joblib


MODEL_FILES = [
    "scaler.joblib",
    "naive_bayes.joblib",
    "knn.joblib",
    "mlp.joblib",
    "feature_names.joblib",
    "best_model_name.joblib",
    "class_feature_means.joblib",
]

RESULT_FILES = {
    "phase5_results.csv": "exp_a_results.csv",
    "phase5_results_raw.csv": "exp_a_results_raw.csv",
    "phase5_per_run_results.csv": "exp_a_per_run_results.csv",
    "phase5_model_comparison.png": "exp_a_model_comparison.png",
    "phase5_confusion_matrices.png": "exp_a_confusion_matrices.png",
    "phase5_feature_importance.png": "exp_a_feature_importance.png",
}


def freeze_experiment_a():
    """Copy Experiment A artifacts without deleting or modifying originals."""
    src_models = Path("models")
    dst_models = Path("models") / "exp_a"
    dst_models.mkdir(parents=True, exist_ok=True)

    for filename in MODEL_FILES:
        src_path = src_models / filename
        dst_path = dst_models / filename
        shutil.copy2(src_path, dst_path)

    src_plots = Path("plots")
    dst_results = Path("results")
    dst_results.mkdir(parents=True, exist_ok=True)

    for src_name, dst_name in RESULT_FILES.items():
        shutil.copy2(src_plots / src_name, dst_results / dst_name)

    return dst_models, dst_results


def verify_frozen_experiment_a(dst_models):
    """Load the frozen Experiment A files and print a quick confirmation."""
    feature_names = joblib.load(dst_models / "feature_names.joblib")
    best_model = joblib.load(dst_models / "best_model_name.joblib")
    scaler = joblib.load(dst_models / "scaler.joblib")
    mlp = joblib.load(dst_models / "mlp.joblib")

    print("Frozen Experiment A model directory:", dst_models)
    print("Feature count:", len(feature_names))
    print("Feature names:", feature_names)
    print("Best model:", best_model)
    print("Scaler mean count:", len(scaler.mean_))
    print("MLP classes:", mlp.classes_.tolist())


if __name__ == "__main__":
    dst_models, dst_results = freeze_experiment_a()
    verify_frozen_experiment_a(dst_models)
    print("Saved Experiment A results to:", dst_results)
