"""Step 1: Reproduce and visualize the collection bias in PhiUSIIL."""

from pathlib import Path
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import pandas as pd

from src.data import load_clean_dataset
from src.features import URLFeatureExtractor


def compute_url_structure_flags(urls):
    """Return a DataFrame of basic URL structure flags for each raw URL."""
    rows = []

    for raw_url in urls:
        clean_url = str(raw_url).strip()
        parse_target = clean_url
        if clean_url and "://" not in clean_url:
            parse_target = "http://" + clean_url

        parsed = urlparse(parse_target)
        hostname = (parsed.hostname or "").lower()

        has_www = 1 if hostname.startswith("www.") else 0
        has_path = 1 if len(parsed.path) > 0 else 0
        uses_https = 1 if clean_url.lower().startswith("https://") else 0
        subdomains = URLFeatureExtractor._count_subdomains(hostname)
        has_non_www_subdomain = 1 if subdomains > 0 else 0

        rows.append(
            {
                "has_www": has_www,
                "has_path": has_path,
                "uses_https": uses_https,
                "has_non_www_subdomain": has_non_www_subdomain,
            }
        )

    return pd.DataFrame(rows)


def compute_feature_stats(features_df, feature_names):
    """Compute per-class mean, min, and max for every current model feature."""
    rows = []
    for feature in feature_names:
        legit_col = features_df[features_df["is_phishing"] == 0][feature]
        phish_col = features_df[features_df["is_phishing"] == 1][feature]
        rows.append(
            {
                "feature": feature,
                "legit_mean": round(float(legit_col.mean()), 4),
                "legit_min": float(legit_col.min()),
                "legit_max": float(legit_col.max()),
                "phish_mean": round(float(phish_col.mean()), 4),
                "phish_min": float(phish_col.min()),
                "phish_max": float(phish_col.max()),
            }
        )
    return pd.DataFrame(rows)


def plot_bias_shares(shares_df, output_path):
    """Save a bar chart comparing structural URL shares between classes."""
    labels = ["Has www.", "Has a path", "Uses HTTPS", "Non-www subdomain"]
    cols = ["has_www", "has_path", "uses_https", "has_non_www_subdomain"]

    legit_pct = [float(shares_df.loc[0, c]) * 100 for c in cols]
    phish_pct = [float(shares_df.loc[1, c]) * 100 for c in cols]

    x = [0, 1, 2, 3]
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars_legit = ax.bar(
        [i - width / 2 for i in x],
        legit_pct,
        width,
        label="Legitimate (0)",
        color="#2b8cbe",
    )
    bars_phish = ax.bar(
        [i + width / 2 for i in x],
        phish_pct,
        width,
        label="Phishing (1)",
        color="#e34a33",
    )

    for bars in (bars_legit, bars_phish):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1.5,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage of URLs (%)")
    ax.set_title("PhiUSIIL Dataset Collection Bias by Class")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_dataset()
    features_df = pd.read_csv(Path("data") / "features.csv")

    flags_df = compute_url_structure_flags(clean_df["URL"])
    flags_df["is_phishing"] = clean_df["is_phishing"].values

    shares_df = flags_df.groupby("is_phishing").mean()
    shares_pct_df = (shares_df * 100).round(2)
    shares_pct_df.index = ["Legitimate (0)", "Phishing (1)"]
    shares_pct_df.to_csv(results_dir / "bias_shares.csv")

    print("Per-class share (%) of URL structural traits:")
    print(shares_pct_df.to_string())

    stats_df = compute_feature_stats(features_df, URLFeatureExtractor.FEATURE_NAMES)
    stats_df.to_csv(results_dir / "bias_feature_stats.csv", index=False)

    print("\nPer-class mean / min / max of all 14 current model features:")
    print(stats_df.to_string(index=False))

    chart_path = plot_bias_shares(shares_df, results_dir / "bias_collection_chart.png")
    print("\nSaved bias chart to:", chart_path)


if __name__ == "__main__":
    main()
