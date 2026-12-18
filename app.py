"""Streamlit web app for real-time URL-text phishing detection."""

from pathlib import Path
from urllib.parse import urlparse

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.features import URLFeatureExtractor
from src.plots import plot_url_vs_class_averages

SAFE_EXAMPLE_URL = "https://www.google.com"
PHISHING_EXAMPLE_URL = "http://secure-login.paypal.verify-account.xyz/update?id=48291"


@st.cache_resource
def load_artifacts(models_dir=Path("models")):
    """Load saved scaler, models, feature order, and class averages once."""
    models_dir = Path(models_dir)
    artifacts = {
        "extractor": URLFeatureExtractor(),
        "scaler": joblib.load(models_dir / "scaler.joblib"),
        "feature_names": joblib.load(models_dir / "feature_names.joblib"),
        "best_model_name": joblib.load(models_dir / "best_model_name.joblib"),
        "class_means": joblib.load(models_dir / "class_feature_means.joblib"),
        "models": {
            "Naive Bayes": joblib.load(models_dir / "naive_bayes.joblib"),
            "kNN": joblib.load(models_dir / "knn.joblib"),
            "MLP": joblib.load(models_dir / "mlp.joblib"),
        },
    }
    return artifacts


def validate_url(raw_url):
    """Validate pasted URL text and return (clean_url, error_message)."""
    clean_url = (raw_url or "").strip()
    if not clean_url:
        return "", "Please paste a URL before clicking Check."
    if any(ch.isspace() for ch in clean_url):
        return clean_url, "URLs cannot contain spaces. Please remove spaces and try again."
    if not (
        clean_url.lower().startswith("http://")
        or clean_url.lower().startswith("https://")
    ):
        return (
            clean_url,
            "Please include http:// or https:// at the start of the URL "
            "(for example: https://www.google.com).",
        )
    parsed = urlparse(clean_url)
    host = parsed.hostname or ""
    if not host or "." not in host:
        return clean_url, "Please enter a valid domain name (for example: https://example.com)."
    return clean_url, None


def main():
    """Render the single-page Phishing URL Detector Streamlit interface."""
    st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")
    st.title("Phishing URL Detector")
    st.write(
        "Paste any URL below to check whether its text patterns look phishing or safe. "
        "**This app never visits the website**—it analyzes the URL string only."
    )

    artifacts = load_artifacts()

    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""
    if "run_check" not in st.session_state:
        st.session_state["run_check"] = False

    col_ex1, col_ex2, _ = st.columns([1.2, 1.4, 3])
    with col_ex1:
        if st.button("Try Safe Example"):
            st.session_state["url_input"] = SAFE_EXAMPLE_URL
            st.session_state["run_check"] = True
    with col_ex2:
        if st.button("Try Phishing Example"):
            st.session_state["url_input"] = PHISHING_EXAMPLE_URL
            st.session_state["run_check"] = True

    url_text = st.text_input(
        "Paste a URL (including http:// or https://)",
        key="url_input",
        placeholder="https://example.com",
    )

    if st.button("Check URL", type="primary"):
        st.session_state["run_check"] = True

    if not st.session_state["run_check"]:
        return

    clean_url, error_msg = validate_url(url_text)
    if error_msg:
        st.warning(error_msg)
        return

    extractor = artifacts["extractor"]
    feature_names = artifacts["feature_names"]
    scaler = artifacts["scaler"]
    models = artifacts["models"]
    best_model_name = artifacts["best_model_name"]
    class_means = artifacts["class_means"]

    features = extractor.extract(clean_url)
    row_df = pd.DataFrame([features], columns=feature_names)
    row_scaled = scaler.transform(row_df)

    predictions = {}
    for name, model in models.items():
        pred_label = int(model.predict(row_scaled)[0])
        phish_prob = float(model.predict_proba(row_scaled)[0][1])
        predictions[name] = (pred_label, phish_prob)

    best_label, best_prob = predictions[best_model_name]

    st.subheader("Verdict")
    if best_label == 1:
        st.error(
            f"**Phishing** — {best_prob * 100:.1f}% phishing probability "
            f"(primary model: {best_model_name})"
        )
    else:
        st.success(
            f"**Looks safe** — {(1 - best_prob) * 100:.1f}% confidence safe "
            f"({best_prob * 100:.1f}% phishing probability; primary model: {best_model_name})"
        )
    st.caption(
        "Note: Because this app inspects URL text only (no webpage download or blocklist lookup), "
        "'Looks safe' means no phishing URL patterns were detected, not a guarantee of safety."
    )

    left_col, right_col = st.columns([1, 1.35])
    with left_col:
        st.subheader("Warning Signs")
        warnings = extractor.explain(clean_url)
        if warnings:
            for warning in warnings:
                st.markdown(f"- {warning}")
        else:
            st.markdown("- No obvious URL-text red flags detected.")

        st.subheader("Extracted Features")
        feat_table = pd.DataFrame(
            {"Feature": list(features.keys()), "Value": list(features.values())}
        )
        st.dataframe(feat_table, hide_index=True, width="stretch")

    with right_col:
        st.subheader("Feature Comparison Chart")
        fig = plot_url_vs_class_averages(features, class_means)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Model Comparison (Side by Side)")
    model_cols = st.columns(len(models))
    for col, (name, (pred_label, phish_prob)) in zip(model_cols, predictions.items()):
        verdict_text = "Phishing" if pred_label == 1 else "Looks safe"
        tag = " (Primary)" if name == best_model_name else ""
        with col:
            st.metric(
                label=f"{name}{tag}",
                value=verdict_text,
                delta=f"{phish_prob * 100:.1f}% phishing",
                delta_color="inverse" if pred_label == 1 else "normal",
            )


if __name__ == "__main__":
    main()
