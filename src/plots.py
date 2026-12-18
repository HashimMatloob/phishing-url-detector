"""Matplotlib plotting helpers for feature exploration, evaluation, and the app."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def plot_model_comparison(
    summary_df,
    output_path=Path("plots") / "phase5_model_comparison.png",
    title="5-Run Model Comparison (PhiUSIIL 50k Stratified Sample)",
):
    """Plot a grouped bar chart with error bars (mean +/- std) for the 3 models."""
    metrics = ["accuracy", "precision", "recall", "f1"]
    models = summary_df["model"].tolist()
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#4c72b0", "#dd8452", "#55a868"]
    all_means = []

    for idx, model_name in enumerate(models):
        row = summary_df[summary_df["model"] == model_name].iloc[0]
        means = [row[f"{m}_mean"] for m in metrics]
        stds = [row[f"{m}_std"] for m in metrics]
        all_means.extend(means)
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=model_name,
            color=colors[idx % len(colors)],
        )
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    min_val = min(all_means) if all_means else 0.0
    y_bottom = 0.95 if min_val >= 0.955 else max(0.0, round(min_val - 0.1, 1))
    y_top = 1.008 if min_val >= 0.955 else 1.06

    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1 Score"])
    ax.set_ylim(y_bottom, y_top)
    ax.set_ylabel("Score (5-run mean ± std)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_confusion_matrices(
    confusion_matrices,
    output_path=Path("plots") / "phase5_confusion_matrices.png",
):
    """Plot confusion matrices side by side for all three models."""
    fig, axes = plt.subplots(1, len(confusion_matrices), figsize=(13, 4.2))
    if len(confusion_matrices) == 1:
        axes = [axes]

    labels = ["Legitimate (0)", "Phishing (1)"]
    for ax, (model_name, cm) in zip(axes, confusion_matrices.items()):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(model_name)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{int(cm[i, j]):,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Confusion Matrices on Test Split (10,000 URLs)", fontsize=13)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_feature_importance(
    importance_df,
    output_path=Path("plots") / "phase5_feature_importance.png",
    title="Permutation Feature Importance (Best Model: MLP)",
):
    """Plot horizontal bar chart of permutation feature importance."""
    ordered = importance_df.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        ordered["feature"],
        ordered["importance_mean"],
        xerr=ordered["importance_std"],
        capsize=3,
        color="#4c72b0",
    )
    ax.set_xlabel("Mean Decrease in F1 Score (Permutation Importance)")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_url_vs_class_averages(url_features, class_means_df):
    """Build a Matplotlib figure comparing one URL's features to class averages."""
    selected = [
        "url_length",
        "dot_count",
        "domain_hyphens",
        "digit_count",
        "subdomain_count",
        "path_length",
        "special_char_count",
    ]
    x = np.arange(len(selected))
    width = 0.26

    url_vals = [float(url_features[f]) for f in selected]
    legit_vals = [float(class_means_df.loc[0, f]) for f in selected]
    phish_vals = [float(class_means_df.loc[1, f]) for f in selected]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    b1 = ax.bar(x - width, legit_vals, width, label="Avg Legitimate", color="#2b8cbe")
    b2 = ax.bar(x, url_vals, width, label="This URL", color="#fdae6b")
    b3 = ax.bar(x + width, phish_vals, width, label="Avg Phishing", color="#e34a33")

    for bars in (b1, b2, b3):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.4,
                f"{height:.1f}" if height % 1 else f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "URL\nLength",
            "Dots",
            "Domain\nHyphens",
            "Digits",
            "Subdomains",
            "Path\nLength",
            "Special\nChars",
        ],
        fontsize=9,
    )
    ax.set_ylabel("Feature Value")
    ax.set_title("This URL vs. Average Legitimate & Phishing URLs")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def plot_host_vs_class_averages(host_features, class_means_df):
    """Build a neobrutalist Matplotlib bar chart comparing host features to class averages."""
    selected = [
        "host_length",
        "dot_count",
        "hyphen_count",
        "digit_count",
        "special_char_count",
        "tld_length",
    ]
    x = np.arange(len(selected))
    width = 0.26

    host_vals = [float(host_features[f]) for f in selected]
    legit_vals = [float(class_means_df.loc[0, f]) for f in selected]
    phish_vals = [float(class_means_df.loc[1, f]) for f in selected]

    # Saturated colors from design/DESIGN.md with dark edges and no grid lines.
    # Sized for the Row 3 left column (~700px wide) so labels stay crisp at 100% zoom.
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)
    fig.patch.set_facecolor("#FBFBF9")
    ax.set_facecolor("#FFFFFF")

    b1 = ax.bar(
        x - width,
        legit_vals,
        width,
        label="Avg Legitimate",
        color="#432DD7",
        edgecolor="#1C293C",
        linewidth=2.2,
    )
    b2 = ax.bar(
        x,
        host_vals,
        width,
        label="This Host",
        color="#FDC800",
        edgecolor="#1C293C",
        linewidth=2.2,
    )
    b3 = ax.bar(
        x + width,
        phish_vals,
        width,
        label="Avg Phishing",
        color="#DC2626",
        edgecolor="#1C293C",
        linewidth=2.2,
    )

    max_height = max(max(legit_vals), max(host_vals), max(phish_vals), 1.0)
    ax.set_ylim(0, max_height * 1.18)

    for bars in (b1, b2, b3):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + max_height * 0.02,
                f"{height:.1f}" if height % 1 else f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#1C293C",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Host\nLength",
            "Dots",
            "Hyphens",
            "Digits",
            "Special\nChars",
            "TLD\nLength",
        ],
        fontsize=11,
        fontweight="bold",
        color="#1C293C",
    )
    ax.tick_params(axis="y", labelsize=11, colors="#1C293C", width=2)
    ax.tick_params(axis="x", width=2, colors="#1C293C")
    ax.set_ylabel("Feature Value", fontsize=12, fontweight="bold", color="#1C293C")
    ax.set_title(
        "Normalized Host vs. Average Legitimate & Phishing Domains",
        fontsize=14.5,
        fontweight="bold",
        color="#1C293C",
        pad=14,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#1C293C")
    ax.spines["left"].set_linewidth(2.2)
    ax.spines["bottom"].set_color("#1C293C")
    ax.spines["bottom"].set_linewidth(2.2)

    legend = ax.legend(
        frameon=True,
        facecolor="#FBFBF9",
        edgecolor="#1C293C",
        framealpha=1.0,
        fontsize=11,
    )
    legend.get_frame().set_linewidth(2.2)
    for text in legend.get_texts():
        text.set_fontweight("bold")
        text.set_color("#1C293C")

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    df = pd.read_csv(Path("data") / "features.csv")
    saved = plot_feature_histograms(df)
    print("Saved histogram image to:", saved)
