"""Step 4 helper: Train and save final Experiment B2 (B1 Top-20 TLDs) app artifacts.

Trains the deployed model bundle on seed 4's 40,000-row training split (80% of the
50,000 stratified sample, matching src/train_exp_b.py and Step 3). Because seeds 0-4
draw different 80/20 splits of the same 50k sample, seed 4's 40k training rows overlap
with seed 0's earlier tuning/test rows; the saved bundle is strictly for live app
inference and is never re-evaluated on seed 0 splits.
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.exp_b2_features import build_b1_dataframe, select_top_tlds
from src.exp_b2_step3_eval import B1_THRESHOLDS, load_50k_sample_with_hosts
from src.models import ModelTrainer


def save_exp_b2_artifacts(models_dir=Path("models") / "exp_b2", final_seed=4):
    """Train B1 (Top 20 TLDs) on seed 4 training split and save all app artifacts."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    sample_df = load_50k_sample_with_hosts()
    train_df, _ = train_test_split(
        sample_df,
        test_size=0.2,
        stratify=sample_df["is_phishing"],
        random_state=final_seed,
    )
    train_df = train_df.reset_index(drop=True)
    y_train = train_df["is_phishing"].to_numpy()

    top20_tlds = select_top_tlds(train_df["normalized_host"], top_n=20)
    X_train_df = build_b1_dataframe(train_df, top20_tlds)
    feature_names = list(X_train_df.columns)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)

    trainer = ModelTrainer(feature_names=feature_names)
    models = trainer.build_models(random_state=final_seed)
    for model in models.values():
        model.fit(X_train_scaled, y_train)

    # Save class feature averages using training rows only so test never leaks.
    means_df = X_train_df.copy()
    means_df["is_phishing"] = y_train
    class_means_df = means_df.groupby("is_phishing")[feature_names].mean()

    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump(models["Naive Bayes"], models_dir / "naive_bayes.joblib")
    joblib.dump(models["kNN"], models_dir / "knn.joblib")
    joblib.dump(models["MLP"], models_dir / "mlp.joblib")
    joblib.dump(feature_names, models_dir / "feature_names.joblib")
    joblib.dump("MLP", models_dir / "best_model_name.joblib")
    joblib.dump(class_means_df, models_dir / "class_feature_means.joblib")
    joblib.dump(top20_tlds, models_dir / "top_tlds.joblib")
    joblib.dump(dict(B1_THRESHOLDS), models_dir / "thresholds.joblib")

    # Save readable JSON copies next to the models too.
    with open(models_dir / "top_tlds.json", "w", encoding="utf-8") as fh:
        json.dump(top20_tlds, fh, indent=2)
    with open(models_dir / "thresholds.json", "w", encoding="utf-8") as fh:
        json.dump(dict(B1_THRESHOLDS), fh, indent=2)

    # Reload verification.
    reloaded_mlp = joblib.load(models_dir / "mlp.joblib")
    reloaded_scaler = joblib.load(models_dir / "scaler.joblib")
    sample_rows = X_train_df.iloc[:10]
    orig_prob = models["MLP"].predict_proba(scaler.transform(sample_rows))
    reload_prob = reloaded_mlp.predict_proba(reloaded_scaler.transform(sample_rows))
    assert np.allclose(orig_prob, reload_prob), "Reloaded MLP probabilities differed!"

    return models_dir, feature_names, top20_tlds, dict(B1_THRESHOLDS)


if __name__ == "__main__":
    models_dir, feature_names, top20_tlds, thresholds = save_exp_b2_artifacts()
    print(f"Saved Experiment B2 artifacts to: {models_dir}")
    print(f"Feature count ({len(feature_names)}):", feature_names)
    print("Top 20 TLDs:", top20_tlds)
    print("Thresholds:", thresholds)
