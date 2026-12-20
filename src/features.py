"""URL lexical feature extraction and plain-language warning explanations."""

from pathlib import Path
import re
from urllib.parse import urlparse

import pandas as pd

from src.data import deduplicate_by_host, load_clean_dataset


class URLFeatureExtractor:
    """Extract numeric features and human-readable phishing warnings from a URL."""

    FEATURE_NAMES = [
        "url_length",
        "dot_count",
        "has_at",
        "domain_hyphens",
        "uses_https",
        "digit_count",
        "has_ip",
        "subdomain_count",
        "suspicious_keyword_count",
        "has_punycode",
        "path_length",
        "query_param_chars",
        "is_shortener",
        "special_char_count",
    ]

    # Experiment B uses host-only features (no https, path, query, keywords, @, or subdomains).
    HOST_FEATURE_NAMES = [
        "host_length",
        "dot_count",
        "hyphen_count",
        "digit_count",
        "digit_ratio",
        "special_char_count",
        "has_ip",
        "has_punycode",
        "tld_length",
    ]

    SUSPICIOUS_KEYWORDS = (
        "login",
        "verify",
        "secure",
        "account",
        "update",
        "bank",
    )

    URL_SHORTENERS = {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rb.gy",
        "cutt.ly",
    }

    # Matches IPv4 addresses like 192.168.1.45 (with optional port).
    _IPV4_PATTERN = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

    def __init__(
        self,
        max_url_length=50,
        max_dots=3,
        max_domain_hyphens=1,
        max_digits=3,
        max_subdomains=1,
        max_path_length=30,
        max_query_chars=3,
        max_special_chars=8,
    ):
        """Initialize extractor with fixed feature order and warning thresholds."""
        self.feature_names = list(self.FEATURE_NAMES)
        self.host_feature_names = list(self.HOST_FEATURE_NAMES)
        self.max_url_length = max_url_length
        self.max_dots = max_dots
        self.max_domain_hyphens = max_domain_hyphens
        self.max_digits = max_digits
        self.max_subdomains = max_subdomains
        self.max_path_length = max_path_length
        self.max_query_chars = max_query_chars
        self.max_special_chars = max_special_chars

    @staticmethod
    def _clean_and_parse(url):
        """Normalize whitespace and parse URL into (clean_url, parsed, hostname)."""
        clean_url = str(url or "").strip()
        # Add a temporary scheme only for parsing if the user omitted http://
        parse_target = clean_url
        if clean_url and "://" not in clean_url:
            parse_target = "http://" + clean_url
        try:
            parsed = urlparse(parse_target)
            hostname = (parsed.hostname or "").lower()
        except ValueError:
            parsed = urlparse("")
            hostname = ""
        return clean_url, parsed, hostname

    @classmethod
    def _count_subdomains(cls, hostname):
        """Count extra subdomain levels beyond the main domain + TLD."""
        if not hostname or cls._IPV4_PATTERN.search(hostname):
            return 0
        parts = [p for p in hostname.split(".") if p]
        # Ignore leading 'www' so standard https://www.example.com counts as 0 extra subdomains.
        if parts and parts[0] == "www":
            parts = parts[1:]
        return max(len(parts) - 2, 0)

    def extract(self, url):
        """Extract the 14 numeric features from a URL string as an ordered dict."""
        clean_url, parsed, hostname = self._clean_and_parse(url)
        lower_url = clean_url.lower()

        uses_https = 1 if lower_url.startswith("https://") else 0
        has_ip = 1 if self._IPV4_PATTERN.search(hostname) else 0
        keyword_hits = sum(1 for kw in self.SUSPICIOUS_KEYWORDS if kw in lower_url)
        query_chars = parsed.query.count("&") + parsed.query.count("=")
        special_chars = sum(1 for ch in clean_url if not ch.isalnum())

        return {
            "url_length": len(clean_url),
            "dot_count": clean_url.count("."),
            "has_at": 1 if "@" in clean_url else 0,
            "domain_hyphens": hostname.count("-"),
            "uses_https": uses_https,
            "digit_count": sum(1 for ch in clean_url if ch.isdigit()),
            "has_ip": has_ip,
            "subdomain_count": self._count_subdomains(hostname),
            "suspicious_keyword_count": keyword_hits,
            "has_punycode": 1 if "xn--" in hostname else 0,
            "path_length": len(parsed.path),
            "query_param_chars": query_chars,
            "is_shortener": 1 if hostname in self.URL_SHORTENERS else 0,
            "special_char_count": special_chars,
        }

    def explain(self, url):
        """Return a list of plain-language warning strings triggered by the URL."""
        clean_url, _, hostname = self._clean_and_parse(url)
        if not clean_url:
            return ["URL is empty."]

        features = self.extract(clean_url)
        lower_url = clean_url.lower()
        warnings = []

        if features["uses_https"] == 0:
            warnings.append("Connection is not HTTPS.")
        if features["url_length"] > self.max_url_length:
            warnings.append(f"Unusually long URL ({features['url_length']} characters).")
        if features["dot_count"] > self.max_dots:
            warnings.append(f"Many dots in the URL ({features['dot_count']}).")
        if features["has_at"] == 1:
            warnings.append("Contains '@', which can hide the real destination.")
        if features["domain_hyphens"] > self.max_domain_hyphens:
            warnings.append(
                f"Many hyphens in the domain name ({features['domain_hyphens']})."
            )
        if features["digit_count"] > self.max_digits:
            warnings.append(f"Unusually many digits ({features['digit_count']}).")
        if features["has_ip"] == 1:
            warnings.append(f"Uses an IP address ({hostname}) instead of a domain name.")
        if features["subdomain_count"] > self.max_subdomains:
            warnings.append(
                f"Many subdomain levels ({features['subdomain_count']} extra subdomains)."
            )
        if features["suspicious_keyword_count"] > 0:
            found = [kw for kw in self.SUSPICIOUS_KEYWORDS if kw in lower_url]
            warnings.append(
                "Contains words often used to pressure users: " + ", ".join(found) + "."
            )
        if features["has_punycode"] == 1:
            warnings.append("Contains 'xn--' (possible look-alike Punycode characters).")
        if features["path_length"] > self.max_path_length:
            warnings.append(f"Very long path ({features['path_length']} characters).")
        if features["query_param_chars"] > self.max_query_chars:
            warnings.append("Many query parameters.")
        if features["is_shortener"] == 1:
            warnings.append(f"Shortened link ({hostname}) hides the destination.")
        if features["special_char_count"] > self.max_special_chars:
            warnings.append(
                f"Unusual number of special characters ({features['special_char_count']})."
            )

        return warnings

    def extract_dataframe(self, urls):
        """Extract features for an iterable/Series of URLs into a DataFrame."""
        records = [self.extract(u) for u in urls]
        return pd.DataFrame(records, columns=self.feature_names)

    def normalize_host(self, url):
        """Return lowercase hostname with leading 'www.' removed (Experiment B)."""
        # 1. Safe cleanup: handles None and empty input
        text = str(url or "").strip().lower()
        if text == "":
            return ""

        # 2. urlparse only finds the host if there is a scheme, so add one if missing
        if "://" not in text:
            text = "http://" + text

        # 3. .hostname drops scheme, port, userinfo, path, query and fragment.
        #    Very malformed input can raise ValueError, so we catch it.
        try:
            host = urlparse(text).hostname or ""
        except ValueError:
            return ""

        # 4. Remove a leading 'www.' (removeprefix, NOT lstrip, which would eat the w in wikipedia.org)
        host = host.removeprefix("www.")

        # 5. Return the normalized host
        return host

    def _features_from_normalized_host(self, host):
        """Compute the 9 base host-only features from an already normalized host."""
        host_length = len(host)
        dot_count = host.count(".")
        hyphen_count = host.count("-")
        digit_count = sum(1 for ch in host if ch.isdigit())
        digit_ratio = digit_count / host_length if host_length > 0 else 0.0
        special_char_count = sum(1 for ch in host if not ch.isalnum())
        has_ip = 1 if self._IPV4_PATTERN.search(host) else 0
        has_punycode = 1 if "xn--" in host else 0

        # TLD length is the length of the last part after the final dot (0 for IPs or no dot)
        if "." in host and has_ip == 0:
            tld_length = len(host.split(".")[-1])
        else:
            tld_length = 0

        values = {
            "host_length": host_length,
            "dot_count": dot_count,
            "hyphen_count": hyphen_count,
            "digit_count": digit_count,
            "digit_ratio": digit_ratio,
            "special_char_count": special_char_count,
            "has_ip": has_ip,
            "has_punycode": has_punycode,
            "tld_length": tld_length,
        }

        # Return in the exact order of the feature-names list, because the scaler
        # and models read columns by position, not by name
        return {name: values[name] for name in self.HOST_FEATURE_NAMES}

    def extract_host_features(self, url):
        """Extract the 9 host-only features for Experiment B as an ordered dict."""
        host = self.normalize_host(url)
        return self._features_from_normalized_host(host)

    @classmethod
    def extract_tld_from_host(cls, normalized_host):
        """Return the final TLD label from a normalized host, or '' for IPs/no dots."""
        host = str(normalized_host or "").strip().lower()
        if not host or "." not in host or cls._IPV4_PATTERN.search(host):
            return ""
        return host.split(".")[-1]

    def host_tld_features_from_host(self, normalized_host, top_tlds):
        """Shared Experiment B2 extractor: 9 host features + one-hot top TLDs + tld_other."""
        host = str(normalized_host or "").strip().lower()
        features = self._features_from_normalized_host(host)

        tld = self.extract_tld_from_host(host)
        matched = False
        for candidate in top_tlds:
            col_name = f"tld_{candidate}"
            if tld == candidate:
                features[col_name] = 1
                matched = True
            else:
                features[col_name] = 0
        features["tld_other"] = 0 if matched else 1
        return features

    def extract_host_tld_features(self, url, top_tlds):
        """Normalize URL and extract Experiment B2 features (shared by training and app)."""
        host = self.normalize_host(url)
        return self.host_tld_features_from_host(host, top_tlds)

    def extract_host_tld_dataframe(self, urls, top_tlds):
        """Extract Experiment B2 features for a collection of raw URLs."""
        col_order = self.host_feature_names + [f"tld_{t}" for t in top_tlds] + ["tld_other"]
        records = [self.extract_host_tld_features(u, top_tlds) for u in urls]
        return pd.DataFrame(records, columns=col_order)

    def extract_host_dataframe(self, urls):
        """Extract the 9 host-only features for an iterable/Series of URLs."""
        records = [self.extract_host_features(u) for u in urls]
        return pd.DataFrame(records, columns=self.host_feature_names)


def build_and_save_host_features(
    output_path=Path("data") / "features_exp_b.csv",
):
    """Dedupe by normalized host, extract Experiment B features, and save to CSV."""
    clean_df = load_clean_dataset()
    extractor = URLFeatureExtractor()
    deduped_df = deduplicate_by_host(clean_df, extractor.normalize_host)

    feat_df = extractor.extract_host_dataframe(deduped_df["URL"])
    feat_df["normalized_host"] = deduped_df["normalized_host"].values
    feat_df["is_phishing"] = deduped_df["is_phishing"].values

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(output_path, index=False)
    print(f"\nSaved Experiment B features {feat_df.shape} to: {output_path}")
    return feat_df

def build_and_save_features(
    output_path=Path("data") / "features.csv",
):
    """Load the clean dataset, extract URL features, and save them to CSV."""
    clean_df = load_clean_dataset()
    extractor = URLFeatureExtractor()
    feat_df = extractor.extract_dataframe(clean_df["URL"])
    feat_df["is_phishing"] = clean_df["is_phishing"].values
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(output_path, index=False)
    return feat_df


if __name__ == "__main__":
    extractor = URLFeatureExtractor()
    test_url = "http://paypal.secure-login.xyz/verify"
    print("Test URL:", test_url)
    print("Features:", extractor.extract(test_url))
    print("Warnings:")
    for w in extractor.explain(test_url):
        print(" -", w)
