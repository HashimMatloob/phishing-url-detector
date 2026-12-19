"""Shared 32k train / 8k validation / 10k test split helper for Experiment B2."""

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data import DEFAULT_DATA_PATH
from src.features import URLFeatureExtractor
from src.models import ModelTrainer


def load_exp_b2_indices(
    features_path=Path("data") / "features_exp_b.csv",
    sample_seed=42,
    split_seed=0,
):
    """Return the cleaned DataFrame and train/val/test row indices (32k / 8k / 10k).

    Important: test indices are returned ONLY for Step 3 final evaluation.
    Steps 1 and 2 must only read train_df and val_df.
    """
    trainer = ModelTrainer(
        sample_size=50000,
        test_size=0.2,
        sample_seed=sample_seed,
        feature_names=URLFeatureExtractor.HOST_FEATURE_NAMES,
    )
    import pandas as pd

    full_df = pd.read_csv(features_path)
    sample_df, _ = train_test_split(
        full_df,
        train_size=trainer.sample_size,
        stratify=full_df["is_phishing"],
        random_state=sample_seed,
    )
    sample_df = sample_df.reset_index(drop=True)

    # Split 50,000 sample -> 40,000 train_full / 10,000 untouched test (seed 0)
    train_full_df, test_df = train_test_split(
        sample_df,
        test_size=0.2,
        stratify=sample_df["is_phishing"],
        random_state=split_seed,
    )

    # Carve 20% validation out of train_full -> 32,000 train / 8,000 val (seed 0)
    train_df, val_df = train_test_split(
        train_full_df,
        test_size=0.2,
        stratify=train_full_df["is_phishing"],
        random_state=split_seed,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def scale_train_val(X_train, X_val):
    """Fit StandardScaler on training rows only, then transform train and validation."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, X_val_scaled, scaler
