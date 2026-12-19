"""Step 0 (Experiment B2): Measure the theoretical classification ceiling of the 9 host features."""

from pathlib import Path

import pandas as pd

from src.features import URLFeatureExtractor


def analyze_feature_ceiling(
    features_path=Path("data") / "features_exp_b.csv",
    output_csv=Path("results") / "exp_b2_ceiling.csv",
):
    """Group cleaned hosts by their 9 features and measure label collisions."""
    df = pd.read_csv(features_path)

    # Round digit_ratio to 3 decimals as requested so tiny float noise doesn't split groups.
    work_df = df.copy()
    work_df["digit_ratio"] = work_df["digit_ratio"].round(3)

    feature_cols = list(URLFeatureExtractor.HOST_FEATURE_NAMES)
    grouped = work_df.groupby(feature_cols, sort=False)

    rows = []
    for key_values, group in grouped:
        legit_hosts = group[group["is_phishing"] == 0]["normalized_host"].tolist()
        phish_hosts = group[group["is_phishing"] == 1]["normalized_host"].tolist()

        legit_count = len(legit_hosts)
        phish_count = len(phish_hosts)
        total_count = legit_count + phish_count
        is_mixed = legit_count > 0 and phish_count > 0

        if phish_count > legit_count:
            majority_label = 1
            majority_correct = phish_count
        else:
            majority_label = 0
            majority_correct = legit_count

        row = dict(zip(feature_cols, key_values))
        row["total_count"] = total_count
        row["legit_count"] = legit_count
        row["phish_count"] = phish_count
        row["is_mixed"] = is_mixed
        row["majority_label"] = majority_label
        row["majority_correct"] = majority_correct
        row["example_legit_hosts"] = " | ".join(str(h) for h in legit_hosts[:2])
        row["example_phish_hosts"] = " | ".join(str(h) for h in phish_hosts[:2])
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values(
        by=["total_count", "phish_count"], ascending=False
    ).reset_index(drop=True)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_csv, index=False)

    total_rows = len(work_df)
    distinct_vectors = len(summary_df)
    mixed_df = summary_df[summary_df["is_mixed"]].copy()
    mixed_vectors = len(mixed_df)
    rows_in_mixed = int(mixed_df["total_count"].sum())
    best_correct = int(summary_df["majority_correct"].sum())
    best_accuracy = best_correct / total_rows

    return {
        "total_rows": total_rows,
        "distinct_vectors": distinct_vectors,
        "mixed_vectors": mixed_vectors,
        "rows_in_mixed": rows_in_mixed,
        "best_accuracy": best_accuracy,
        "mixed_top10": mixed_df.head(10),
        "output_csv": output_csv,
    }


def main():
    stats = analyze_feature_ceiling()

    print(f"Total cleaned deduplicated rows: {stats['total_rows']}")
    print(f"Distinct 9-feature vectors: {stats['distinct_vectors']}")
    print(
        f"Vectors with mixed labels (both legit and phishing): {stats['mixed_vectors']} "
        f"({stats['mixed_vectors'] / stats['distinct_vectors'] * 100:.2f}% of vectors, "
        f"covering {stats['rows_in_mixed']} / {stats['total_rows']} rows = "
        f"{stats['rows_in_mixed'] / stats['total_rows'] * 100:.2f}%)"
    )
    print(
        f"Best possible accuracy (majority-class oracle per 9-feature vector): "
        f"{stats['best_accuracy']:.4f} ({stats['best_accuracy'] * 100:.2f}%)"
    )
    print(f"\nSaved full ceiling table to: {stats['output_csv']}")

    print("\nTop 10 most common mixed-label 9-feature vectors:")
    cols_to_show = [
        "host_length",
        "dot_count",
        "hyphen_count",
        "digit_count",
        "digit_ratio",
        "tld_length",
        "total_count",
        "legit_count",
        "phish_count",
        "example_legit_hosts",
        "example_phish_hosts",
    ]
    print(stats["mixed_top10"][cols_to_show].to_string(index=False))


if __name__ == "__main__":
    main()
