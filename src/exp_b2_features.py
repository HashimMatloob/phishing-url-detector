"""Feature helpers for Experiment B2 (kept strictly separate from Exp A and Exp B)."""

from collections import Counter
import math
import re

import pandas as pd

from src.features import URLFeatureExtractor


_IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_VOWELS = set("aeiou")

B2_LITE_SHAPE_FEATURE_NAMES = [
    "host_entropy",
    "vowel_ratio",
    "max_consonant_run",
    "max_digit_run",
]

B2_SHAPE_FEATURE_NAMES = B2_LITE_SHAPE_FEATURE_NAMES + [
    "token_count",
    "max_token_length",
]


def extract_tld(normalized_host):
    """Return the final TLD label from a normalized host, or '' for IPs/no dots."""
    return URLFeatureExtractor.extract_tld_from_host(normalized_host)


def select_top_tlds(hosts, top_n):
    """Pick the top_n most frequent non-empty TLDs from training hosts only."""
    tlds = []
    for host in hosts:
        tld = extract_tld(host)
        if tld:
            tlds.append(tld)
    counts = pd.Series(tlds).value_counts()
    return counts.head(top_n).index.tolist()


def tld_one_hot_dict(normalized_host, top_tlds):
    """Return one-hot TLD dictionary for one host using a fixed top_tlds list."""
    tld = extract_tld(normalized_host)
    row = {}
    matched = False
    for candidate in top_tlds:
        col_name = f"tld_{candidate}"
        if tld == candidate:
            row[col_name] = 1
            matched = True
        else:
            row[col_name] = 0
    row["tld_other"] = 0 if matched else 1
    return row


def build_b1_dataframe(df, top_tlds):
    """Build B1 feature DataFrame via the shared URLFeatureExtractor logic."""
    extractor = URLFeatureExtractor()
    col_order = list(URLFeatureExtractor.HOST_FEATURE_NAMES) + [f"tld_{t}" for t in top_tlds] + ["tld_other"]
    records = [
        extractor.host_tld_features_from_host(host, top_tlds)
        for host in df["normalized_host"]
    ]
    return pd.DataFrame(records, columns=col_order)


def shannon_entropy(text):
    """Compute base-2 Shannon entropy across characters in text."""
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    entropy = 0.0
    for count in counts.values():
        prob = count / total
        entropy -= prob * math.log2(prob)
    return entropy


def extract_text_shape_dict(normalized_host):
    """Extract 6 domain text-shape features from a normalized host string."""
    host = str(normalized_host or "").strip().lower()

    # Vowel ratio over alphabetic letters (isolates pronounceability from digit ratio).
    letter_count = 0
    vowel_count = 0
    consonant_run = 0
    max_consonant_run = 0
    digit_run = 0
    max_digit_run = 0

    for ch in host:
        if "a" <= ch <= "z":
            letter_count += 1
            if ch in _VOWELS:
                vowel_count += 1
                consonant_run = 0
            else:
                consonant_run += 1
                if consonant_run > max_consonant_run:
                    max_consonant_run = consonant_run
            digit_run = 0
        elif ch.isdigit():
            digit_run += 1
            if digit_run > max_digit_run:
                max_digit_run = digit_run
            consonant_run = 0
        else:
            consonant_run = 0
            digit_run = 0

    vowel_ratio = vowel_count / letter_count if letter_count > 0 else 0.0

    # Split on dots and hyphens to inspect label/word chunks.
    tokens = [tok for tok in re.split(r"[.-]", host) if tok]
    token_count = len(tokens)
    max_token_length = max((len(tok) for tok in tokens), default=0)

    return {
        "host_entropy": shannon_entropy(host),
        "vowel_ratio": vowel_ratio,
        "max_consonant_run": max_consonant_run,
        "max_digit_run": max_digit_run,
        "token_count": token_count,
        "max_token_length": max_token_length,
    }


def build_b2_dataframe(df, top_tlds):
    """Build B2 feature DataFrame: B1 (9 host + Top-N TLDs) + 6 text-shape features."""
    b1_df = build_b1_dataframe(df, top_tlds)
    shape_records = [extract_text_shape_dict(host) for host in df["normalized_host"]]
    shape_df = pd.DataFrame(shape_records, columns=B2_SHAPE_FEATURE_NAMES)
    return pd.concat([b1_df.reset_index(drop=True), shape_df.reset_index(drop=True)], axis=1)


def build_b2_lite_dataframe(df, top_tlds):
    """Build B2-lite DataFrame: B1 (Top-N TLDs) + 4 shape features (no token counts)."""
    b1_df = build_b1_dataframe(df, top_tlds)
    shape_records = [extract_text_shape_dict(host) for host in df["normalized_host"]]
    shape_df = pd.DataFrame(shape_records, columns=B2_LITE_SHAPE_FEATURE_NAMES)
    return pd.concat([b1_df.reset_index(drop=True), shape_df.reset_index(drop=True)], axis=1)


# Small hard-coded list of two-part public suffixes for Batch B3.
# Limitation: this simple rule cannot recognize unlisted multi-part suffixes
# (e.g., .eu.cc, .org.uk, .com.br, .co.jp) because we are avoiding extra PSL packages;
# unlisted multi-part suffixes fall back to their last two labels.
TWO_PART_SUFFIXES = {
    "co.uk",
    "com.pk",
    "gov.pk",
    "edu.pk",
    "org.pk",
    "net.pk",
    "com.au",
}


def extract_registered_domain(normalized_host):
    """Strip subdomains using a simple two-part suffix rule (Batch B3)."""
    host = str(normalized_host or "").strip().lower()
    if not host or _IPV4_RE.search(host):
        return host

    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)

    last_two = ".".join(parts[-2:])
    if last_two in TWO_PART_SUFFIXES:
        return ".".join(parts[-3:])
    return last_two


def build_b3_dataframe(df, top_tlds):
    """Build B1 features (9 host + Top-N TLDs) computed on registered domain only."""
    extractor = URLFeatureExtractor()
    reg_hosts = [extract_registered_domain(h) for h in df["normalized_host"]]

    # Recompute the 9 host features directly on registered domains (no subdomains).
    base_df = extractor.extract_host_dataframe(reg_hosts)
    tld_records = [tld_one_hot_dict(h, top_tlds) for h in reg_hosts]
    tld_df = pd.DataFrame(tld_records)
    return pd.concat([base_df.reset_index(drop=True), tld_df.reset_index(drop=True)], axis=1), reg_hosts
