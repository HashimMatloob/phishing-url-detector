"""Streamlit web app for real-time phishing detection using domain-only ML."""

from html import escape
from pathlib import Path
from urllib.parse import urlparse

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.features import URLFeatureExtractor
from src.plots import plot_host_vs_class_averages

SAFE_EXAMPLE_URL = "https://www.dawn.com/news"
PHISHING_EXAMPLE_URL = "http://secure-login.paypal.verify-account.xyz/update?id=48291"
STYLE_PATH = Path("assets") / "style.css"


def load_css(css_path=STYLE_PATH):
    """Read custom CSS from assets/style.css and inject it into the Streamlit page."""
    css_text = Path(css_path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts(models_dir=Path("models") / "exp_b"):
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
            "(for example: https://www.dawn.com/news).",
        )
    parsed = urlparse(clean_url)
    host = parsed.hostname or ""
    if not host or "." not in host:
        return (
            clean_url,
            "Please enter a valid domain name (for example: https://hec.gov.pk).",
        )
    return clean_url, None


def render_section_heading(title, tag):
    """Render a bold neobrutalist section heading with a monospace tag."""
    st.markdown(
        f'<div class="nb-section-heading">'
        f'<span class="nb-section-tag">{escape(tag)}</span>'
        f"<h2>{escape(title)}</h2>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_footer():
    """Render the bottom footer bar."""
    st.markdown(
        '<div class="nb-footer">'
        "OFFLINE URL-TEXT CHECKER • DOMAIN-ONLY ML + RAW URL WARNINGS • NEVER VISITS ANY SITE"
        "</div>",
        unsafe_allow_html=True,
    )


def render_precheck_overview():
    """Render full-width 'How it works' and 'What this app can't do' cards before first check."""
    col_how, col_cant = st.columns(2, gap="large")
    with col_how:
        st.markdown(
            '<div class="nb-overview-card nb-overview-card-info">'
            '<span class="nb-label-caps">HOW IT WORKS</span>'
            "<h3>Domain-Text Analysis + Warning Rules</h3>"
            "<p>1. Your URL is stripped down to its normalized domain (removing <code>https://</code>, <code>www.</code>, and <code>/path</code>).</p>"
            "<p>2. Nine host-only features are scaled and scored by <strong>Naive Bayes</strong>, <strong>kNN</strong>, and <strong>MLP</strong>.</p>"
            "<p>3. Separate warning rules check the full raw URL for non-HTTPS, <code>@</code>, keywords, subdomains, and shorteners.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    with col_cant:
        st.markdown(
            '<div class="nb-overview-card nb-overview-card-warn">'
            '<span class="nb-label-caps">SCOPE & LIMITS</span>'
            "<h3>What This App Can't Do</h3>"
            "<p>• It <strong>never opens or fetches</strong> the website, so it cannot inspect page HTML or fake login forms.</p>"
            "<p>• It does <strong>not</strong> look up WHOIS domain age, SSL certificates, or live blocklists.</p>"
            "<p>• Short, clean-looking lookalike domains can slip past domain-text counts—treat \"no signs found\" as not a guarantee.</p>"
            "</div>",
            unsafe_allow_html=True,
        )


def main():
    """Render the single-page Phishing URL Detector Streamlit interface."""
    st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")
    load_css()

    # Full-width top header strip with static badges (no fake links)
    st.markdown(
        '<div class="nb-header-strip">'
        '<div class="nb-header-top">'
        "<div>"
        '<h1 class="nb-hero-title">Phishing URL Detector</h1>'
        '<p class="nb-hero-sub">'
        "Check pasted URLs using domain-text ML models and raw-URL warning rules."
        "</p>"
        "</div>"
        '<div class="nb-badges">'
        '<span class="nb-label-caps">Text-only: never visits the site</span>'
        '<span class="nb-label-caps nb-label-caps-accent">3 ML Models</span>'
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    artifacts = load_artifacts()

    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""
    if "run_check" not in st.session_state:
        st.session_state["run_check"] = False

    col_ex1, col_ex2, _ = st.columns([1.2, 1.3, 3.5])
    with col_ex1:
        if st.button("Try Safe URL (with path)"):
            st.session_state["url_input"] = SAFE_EXAMPLE_URL
            st.session_state["run_check"] = True
    with col_ex2:
        if st.button("Try Phishing Example"):
            st.session_state["url_input"] = PHISHING_EXAMPLE_URL
            st.session_state["run_check"] = True

    url_text = st.text_input(
        "Paste a URL (including http:// or https://)",
        key="url_input",
        placeholder="https://www.dawn.com/news",
    )

    if st.button("Check URL", type="primary"):
        st.session_state["run_check"] = True

    if not st.session_state["run_check"]:
        render_precheck_overview()
        render_footer()
        return

    clean_url, error_msg = validate_url(url_text)
    if error_msg:
        st.warning(error_msg)
        render_footer()
        return

    extractor = artifacts["extractor"]
    feature_names = artifacts["feature_names"]
    scaler = artifacts["scaler"]
    models = artifacts["models"]
    best_model_name = artifacts["best_model_name"]
    class_means = artifacts["class_means"]

    normalized_host = extractor.normalize_host(clean_url)
    host_features = extractor.extract_host_features(clean_url)
    row_df = pd.DataFrame([host_features], columns=feature_names)
    row_scaled = scaler.transform(row_df)

    predictions = {}
    for name, model in models.items():
        pred_label = int(model.predict(row_scaled)[0])
        phish_prob = float(model.predict_proba(row_scaled)[0][1])
        predictions[name] = (pred_label, phish_prob)

    best_label, best_prob = predictions[best_model_name]
    warnings = extractor.explain(clean_url)
    flagged_count = sum(1 for lbl, _ in predictions.values() if lbl == 1)
    any_secondary_flag = flagged_count > 0

    # Row 1: ML Domain Verdict (left) and Warning Signs (right)
    row1_left, row1_right = st.columns([1.15, 1], gap="large")

    with row1_left:
        render_section_heading("ML Domain Verdict", "STEP 1 • VERDICT")
        if best_label == 1:
            card_class = "nb-verdict-danger"
            badge_text = "HIGH RISK • PHISHING"
            headline = "Phishing"
            meta_text = (
                f"{best_prob * 100:.1f}% phishing probability (primary model: {best_model_name}). "
                "This app checks the domain text only."
            )
        elif any_secondary_flag or warnings:
            card_class = "nb-verdict-warn"
            badge_text = "SUSPICIOUS • CHECK WARNINGS"
            headline = "No phishing signs found in the domain (not a guarantee)"
            meta_text = (
                f"{flagged_count} of 3 models flagged this domain as phishing "
                f"({best_prob * 100:.1f}% phishing probability; primary model: {best_model_name}). "
                "This app checks the domain text only."
            )
        else:
            card_class = "nb-verdict-safe"
            badge_text = "NO DOMAIN SIGNS FOUND"
            headline = "No phishing signs found in the domain (not a guarantee)"
            meta_text = (
                f"{flagged_count} of 3 models flagged this domain as phishing "
                f"({best_prob * 100:.1f}% phishing probability; primary model: {best_model_name}). "
                "This app checks the domain text only."
            )

        st.markdown(
            f'<div class="nb-verdict-card {card_class}">'
            f'<div class="nb-verdict-badge">{escape(badge_text)}</div>'
            f'<p class="nb-verdict-headline">{escape(headline)}</p>'
            f'<p class="nb-verdict-meta">{escape(meta_text)}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="nb-info-box">'
            f"<strong>How this works:</strong> The ML verdict looks at the normalized domain only "
            f"(<code>{escape(normalized_host)}</code>), while Warning Signs check the full raw URL."
            f"</div>",
            unsafe_allow_html=True,
        )

    with row1_right:
        render_section_heading("Warning Signs (Full Raw URL Checks)", "STEP 2 • WARNINGS")
        if warnings:
            for warning in warnings:
                st.markdown(
                    f'<div class="nb-warning-row">{escape(warning)}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div class="nb-warning-row nb-warning-row-clean">'
                "No obvious raw-URL red flags detected."
                "</div>",
                unsafe_allow_html=True,
            )

    # Row 2: Three equal-width model cards across full width
    render_section_heading("Model Comparison (Side by Side)", "STEP 3 • 3 MODELS")
    model_cols = st.columns(len(models), gap="medium")
    for col, (name, (pred_label, phish_prob)) in zip(model_cols, predictions.items()):
        verdict_text = (
            "Phishing"
            if pred_label == 1
            else "No phishing signs found in the domain (not a guarantee)"
        )
        is_primary = name == best_model_name
        card_cls = "nb-model-card nb-model-card-primary" if is_primary else "nb-model-card"
        prob_cls = "nb-prob-danger" if pred_label == 1 else "nb-prob-safe"
        tag = " (Primary)" if is_primary else ""
        with col:
            st.markdown(
                f'<div class="{card_cls}">'
                f'<div class="nb-model-name">{escape(name)}{escape(tag)}</div>'
                f'<div class="nb-model-verdict">{escape(verdict_text)}</div>'
                f'<div class="nb-model-prob {prob_cls}">{phish_prob * 100:.1f}% phishing</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # Row 3: Chart (left) and extracted host features table (right)
    row3_left, row3_right = st.columns([1.45, 1], gap="large")
    with row3_left:
        render_section_heading("Host Feature Comparison Chart", "STEP 4 • CHART")
        fig = plot_host_vs_class_averages(host_features, class_means)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with row3_right:
        render_section_heading("Extracted Host Features (Model Inputs)", "STEP 5 • FEATURES")
        feat_table = pd.DataFrame(
            {"Feature": list(host_features.keys()), "Value": list(host_features.values())}
        )
        st.dataframe(feat_table, hide_index=True, width="stretch")

    render_footer()


if __name__ == "__main__":
    main()
