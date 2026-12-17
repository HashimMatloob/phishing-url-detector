"""Matplotlib plotting helpers for feature exploration and model evaluation."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_feature_histograms(
    features_df,
    columns=None,
    output_path=Path("plots") / "phase3_feature_histograms.png",
):
    """Plot overlapping histograms of selected URL features split by class."""
    if columns is None:
        columns = ["url_length", "dot_count", "digit_count", "subdomain_count"]

    legit = features_df[features_df["is_phishing"] == 0]
    phish = features_df[features_df["is_phishing"] == 1]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, columns):
        # Clip extreme 99.5th-percentile outliers so the main distribution stays readable.
        upper = float(features_df[col].quantile(0.995))
        upper = max(upper, 5.0)
        legit_vals = legit[col].clip(upper=upper)
        phish_vals = phish[col].clip(upper=upper)

        ax.hist(
            legit_vals,
            bins=25,
            alpha=0.6,
            density=True,
            label="Legitimate (0)",
            color="#2b8cbe",
        )
        ax.hist(
            phish_vals,
            bins=25,
            alpha=0.6,
            density=True,
            label="Phishing (1)",
            color="#e34a33",
        )
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend()

    fig.suptitle("Phase 3: URL Features by Class (PhiUSIIL)", fontsize=13)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    df = pd.read_csv(Path("data") / "features.csv")
    saved = plot_feature_histograms(df)
    print("Saved histogram image to:", saved)
