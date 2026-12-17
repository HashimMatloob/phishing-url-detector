"""Data loading and preparation helpers for the PhiUSIIL phishing dataset."""

from pathlib import Path
import pandas as pd

DEFAULT_DATA_PATH = Path("data") / "PhiUSIIL_Phishing_URL_Dataset.csv"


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
