"""Model training helpers for Naive Bayes, kNN, and MLP classifiers."""

from pathlib import Path
import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.features import URLFeatureExtractor


class ModelTrainer:
    """Handle stratified sampling, scaling, and training for the three classifiers."""

    def __init__(
        self,
        sample_size=50000,
        test_size=0.2,
        sample_seed=42,
        n_neighbors=5,
        mlp_hidden_layers=(64, 32),
        mlp_max_iter=300,
        feature_names=None,
    ):
        """Configure sampling, train/test split, and model hyperparameters."""
        self.sample_size = sample_size
        self.test_size = test_size
        self.sample_seed = sample_seed
        self.n_neighbors = n_neighbors
        self.mlp_hidden_layers = mlp_hidden_layers
        self.mlp_max_iter = mlp_max_iter
        if feature_names is not None:
            self.feature_names = list(feature_names)
        else:
            self.feature_names = list(URLFeatureExtractor.FEATURE_NAMES)

    def load_sample(self, features_path=Path("data") / "features.csv"):
        """Load extracted features and return a shared stratified sample (X, y)."""
        df = pd.read_csv(features_path)
        X = df[self.feature_names]
        y = df["is_phishing"]

        if self.sample_size and self.sample_size < len(df):
            X_sample, _, y_sample, _ = train_test_split(
                X,
                y,
                train_size=self.sample_size,
                stratify=y,
                random_state=self.sample_seed,
            )
            return X_sample.reset_index(drop=True), y_sample.reset_index(drop=True)

        return X, y

    def split_and_scale(self, X, y, random_state=42):
        """Split 80/20 stratified, fit StandardScaler on train only, and transform both."""
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            stratify=y,
            random_state=random_state,
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler

    def build_models(self, random_state=42):
        """Create fresh untrained instances of Naive Bayes, kNN, and MLP."""
        return {
            "Naive Bayes": GaussianNB(),
            "kNN": KNeighborsClassifier(n_neighbors=self.n_neighbors),
            "MLP": MLPClassifier(
                hidden_layer_sizes=self.mlp_hidden_layers,
                max_iter=self.mlp_max_iter,
                early_stopping=True,
                random_state=random_state,
            ),
        }

    def train_and_evaluate_once(self, X, y, random_state=42):
        """Train all three models on one split and return metrics, CMs, models, scaler."""
        X_train_s, X_test_s, y_train, y_test, scaler = self.split_and_scale(
            X, y, random_state=random_state
        )
        models = self.build_models(random_state=random_state)

        rows = []
        confusion_matrices = {}
        trained_models = {}

        for name, model in models.items():
            t0 = time.perf_counter()
            model.fit(X_train_s, y_train)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = model.predict(X_test_s)
            predict_time = time.perf_counter() - t1

            rows.append(
                {
                    "model": name,
                    "accuracy": accuracy_score(y_test, y_pred),
                    "precision": precision_score(y_test, y_pred, pos_label=1),
                    "recall": recall_score(y_test, y_pred, pos_label=1),
                    "f1": f1_score(y_test, y_pred, pos_label=1),
                    "train_time_s": train_time,
                    "predict_time_s": predict_time,
                }
            )
            confusion_matrices[name] = confusion_matrix(y_test, y_pred)
            trained_models[name] = model

        results_df = pd.DataFrame(rows)
        return results_df, confusion_matrices, trained_models, scaler


if __name__ == "__main__":
    trainer = ModelTrainer()
    X, y = trainer.load_sample()
    print(f"Stratified sample shape: {X.shape}")
    print("Class balance in sample (0=legitimate, 1=phishing):")
    print(y.value_counts())

    results_df, cms, _, _ = trainer.train_and_evaluate_once(X, y, random_state=42)
    print("\nPhase 4 single-run metrics (phishing class = 1):")
    print(results_df.to_string(index=False))

    print("\nConfusion matrices [[TN, FP], [FN, TP]]:")
    for model_name, cm in cms.items():
        print(f"\n{model_name}:\n{cm}")
