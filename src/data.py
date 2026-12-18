"""Data loading and preparation helpers for the PhiUSIIL phishing dataset."""

import io
from pathlib import Path
import pandas as pd

DEFAULT_DATA_PATH = Path("data") / "PhiUSIIL_Phishing_URL_Dataset.csv"
DEFAULT_REALISTIC_TEST_PATH = Path("data") / "realistic_test_urls.csv"


def load_raw_dataset(filepath=DEFAULT_DATA_PATH):
    """Load the raw PhiUSIIL CSV file into a pandas DataFrame."""
    return pd.read_csv(filepath)


def clean_dataset(raw_df):
    """Keep only URL and a flipped label where 1=phishing and 0=legitimate."""
    df = raw_df[["URL", "label"]].copy()
    df["is_phishing"] = 1 - df["label"]
    return df[["URL", "is_phishing"]]


def load_clean_dataset(filepath=DEFAULT_DATA_PATH):
    """Load the CSV and return the cleaned two-column DataFrame."""
    raw_df = load_raw_dataset(filepath)
    return clean_dataset(raw_df)


def deduplicate_by_host(clean_df, normalize_fn):
    """Keep one row per normalized host and drop hosts that appear with both labels."""
    df = clean_df.copy()

    print("Class counts BEFORE host deduplication (0=legitimate, 1=phishing):")
    print(df["is_phishing"].value_counts().sort_index())
    print("Total rows before:", len(df))

    # Normalize every URL to its lowercase domain without 'www.'
    df["normalized_host"] = [normalize_fn(url) for url in df["URL"]]

    # Drop any row whose host could not be parsed (empty string)
    empty_count = int((df["normalized_host"] == "").sum())
    if empty_count > 0:
        print(f"Dropping {empty_count} rows with empty normalized host.")
        df = df[df["normalized_host"] != ""].copy()

    # Find hosts that appear as BOTH legitimate (0) and phishing (1)
    labels_per_host = df.groupby("normalized_host")["is_phishing"].nunique()
    conflicting_hosts = labels_per_host[labels_per_host > 1].index
    conflict_rows = int(df["normalized_host"].isin(conflicting_hosts).sum())
    print(
        f"Conflicting hosts with both labels: {len(conflicting_hosts)} hosts "
        f"({conflict_rows} rows dropped)"
    )

    df = df[~df["normalized_host"].isin(conflicting_hosts)].copy()

    # Keep only one row per normalized host so train and test never share the same domain
    before_dedupe = len(df)
    df = df.drop_duplicates(subset=["normalized_host"], keep="first").reset_index(drop=True)
    print(f"Duplicate-host rows removed: {before_dedupe - len(df)}")

    print("\nClass counts AFTER host deduplication (0=legitimate, 1=phishing):")
    print(df["is_phishing"].value_counts().sort_index())
    print("Total rows after:", len(df))

    return df


def load_realistic_test_urls(filepath=DEFAULT_REALISTIC_TEST_PATH):
    """Load the held-out realistic test CSV (skips # comment lines and blank rows)."""
    with open(filepath, "r", encoding="utf-8") as handle:
        # Only skip lines that start with '#'; keep '#' if it appears inside a URL fragment.
        kept_lines = [
            line for line in handle if line.strip() and not line.lstrip().startswith("#")
        ]

    df = pd.read_csv(io.StringIO("".join(kept_lines)))

    # If a user pasted bare URLs below the phishing header without ",1,note",
    # raise a clear error instead of silently dropping them.
    missing_labels = df[df["label"].isna()]["url"].dropna().tolist()
    if missing_labels:
        raise ValueError(
            "Some rows in realistic_test_urls.csv are missing ',label': "
            + ", ".join(str(u) for u in missing_labels[:3])
        )

    df = df.dropna(subset=["url", "label"]).copy()

    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"] != ""].copy()

    df["label"] = df["label"].astype(int)
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels in realistic_test_urls.csv must be 0 or 1.")

    if "note" not in df.columns:
        df["note"] = ""
    df["note"] = df["note"].fillna("").astype(str).str.strip()

    return df.reset_index(drop=True)


def print_class_samples_and_stats(raw_df, clean_df, n=10, random_state=42):
    """Print sample URLs per class, grouped length stats, and one raw sample row."""
    phishing_urls = clean_df[clean_df["is_phishing"] == 1]["URL"].sample(
        n, random_state=random_state
    )
    legit_urls = clean_df[clean_df["is_phishing"] == 0]["URL"].sample(
        n, random_state=random_state
    )

    print(f"\n{n} sample phishing URLs (is_phishing=1):")
    for url in phishing_urls:
        print(" -", url)

    print(f"\n{n} sample legitimate URLs (is_phishing=0):")
    for url in legit_urls:
        print(" -", url)

    stats_df = clean_df.copy()
    stats_df["url_length"] = stats_df["URL"].str.len()
    print("\nURL length stats grouped by is_phishing (0=legitimate, 1=phishing):")
    print(stats_df.groupby("is_phishing")["url_length"].agg(["count", "mean", "median", "min", "max"]))

    print("\nSample raw row (first phishing row) for report:")
    sample_phish_row = raw_df[raw_df["label"] == 0].iloc[0]
    for col in ["URL", "URLLength", "Domain", "TLD", "NoOfSubDomain", "IsHTTPS", "LineOfCode", "label"]:
        print(f"  {col}: {sample_phish_row[col]}")


if __name__ == "__main__":
    raw_df = load_raw_dataset()
    clean_df = clean_dataset(raw_df)

    print("Raw shape:", raw_df.shape)
    print("Clean shape:", clean_df.shape)

    print("\nRaw label counts (1=legitimate, 0=phishing):")
    print(raw_df["label"].value_counts())

    print("\nCleaned is_phishing counts (1=phishing, 0=legitimate):")
    print(clean_df["is_phishing"].value_counts())

    print("\nMissing values per column:")
    print(clean_df.isna().sum())

    print("\nDuplicate URLs:", clean_df["URL"].duplicated().sum())
    print("\nFirst 5 cleaned rows:")
    print(clean_df.head())

    print_class_samples_and_stats(raw_df, clean_df)
