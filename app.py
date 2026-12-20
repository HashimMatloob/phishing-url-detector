"""Streamlit web app for real-time phishing detection using domain-only ML."""

from html import escape
from pathlib import Path
import time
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

CORNER_MARKERS_HTML = (
    '<span class="cm-tl"></span>'
    '<span class="cm-tr"></span>'
    '<span class="cm-bl"></span>'
    '<span class="cm-br"></span>'
)


def load_css(css_path=STYLE_PATH):
    """Read custom CSS from assets/style.css and inject it into the Streamlit page."""
    css_text = Path(css_path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts(models_dir=Path("models") / "exp_b2"):
    """Load saved scaler, models, feature order, TLD list, thresholds, and class means."""
    models_dir = Path(models_dir)
    artifacts = {
        "extractor": URLFeatureExtractor(),
        "scaler": joblib.load(models_dir / "scaler.joblib"),
        "feature_names": joblib.load(models_dir / "feature_names.joblib"),
        "best_model_name": joblib.load(models_dir / "best_model_name.joblib"),
        "class_means": joblib.load(models_dir / "class_feature_means.joblib"),
        "top_tlds": joblib.load(models_dir / "top_tlds.joblib"),
        "thresholds": joblib.load(models_dir / "thresholds.joblib"),
        "models": {
            "Naive Bayes": joblib.load(models_dir / "naive_bayes.joblib"),
            "kNN": joblib.load(models_dir / "knn.joblib"),
            "MLP": joblib.load(models_dir / "mlp.joblib"),
        },
    }
    return artifacts


def safe_load_artifacts(models_dir=Path("models") / "exp_b2"):
    """Load model artifacts and return (artifacts_or_None, error_message_or_None)."""
    try:
        return load_artifacts(models_dir), None
    except Exception as exc:
        return None, str(exc)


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
    try:
        parsed = urlparse(clean_url)
        host = (parsed.hostname or "").strip().lower()
        # Accessing parsed.port validates out-of-range or non-numeric ports (raises ValueError).
        _ = parsed.port
    except ValueError:
        return (
            clean_url,
            "Please enter a valid URL (malformed brackets, host, or port).",
        )

    host_no_trailing_dot = host[:-1] if host.endswith(".") else host
    labels = host_no_trailing_dot.split(".")
    if len(labels) < 2 or any(not lbl for lbl in labels):
        return (
            clean_url,
            "Please enter a valid domain name (for example: https://hec.gov.pk).",
        )
    for lbl in labels:
        if lbl.startswith("-") or lbl.endswith("-") or not all(
            ch.isalnum() or ch == "-" for ch in lbl
        ):
            return (
                clean_url,
                "Please enter a valid domain name (labels can only use letters, digits, and inner hyphens).",
            )
    return clean_url, None


def render_mono_rail(left_label, right_label="", extra_class=""):
    """Render a compact monospace utility rail header."""
    right_html = (
        f'<span class="mono-rail-muted">{escape(right_label)}</span>'
        if right_label
        else ""
    )
    cls = f"mono-rail {extra_class}".strip()
    st.markdown(
        f'<div class="{cls}"><span>{escape(left_label)}</span>{right_html}</div>',
        unsafe_allow_html=True,
    )


def render_footer():
    """Render the monochrome framed footer rail."""
    st.markdown(
        '<div class="td-footer">'
        "<span>TEXT-ONLY URL ANALYZER • DOMAIN-ONLY ML + RAW HEURISTICS</span>"
        "<span>NEVER VISITS OR FETCHES ANY SITE</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_precheck_overview():
    """Render 'AWAITING INPUT' blinking cursor and overview panels before first check."""
    st.markdown(
        '<div class="td-awaiting-bar">'
        "<span>AWAITING INPUT</span>"
        '<span class="td-cursor" aria-hidden="true"></span>'
        "</div>",
        unsafe_allow_html=True,
    )
    col_how, col_cant = st.columns(2, gap="medium")
    with col_how:
        st.markdown(
            f'<div class="grad-shell grad-shell-hover corner-marks td-reveal td-d1">{CORNER_MARKERS_HTML}'
            '<div class="grad-inner td-overview-inner">'
            '<div class="mono-rail"><span>ARC // PIPELINE</span><span class="mono-rail-muted">30 HOST + TLD FEATURES</span></div>'
            "<h3>Domain-Text Analysis + Heuristic Warnings</h3>"
            "<p>1. Your URL is normalized to its domain (stripping <code>https://</code>, <code>www.</code>, and <code>/path</code>).</p>"
            "<p>2. Thirty host and Top-20 TLD features are scaled and scored by <strong>Naive Bayes</strong>, <strong>kNN</strong>, and <strong>MLP</strong>.</p>"
            "<p>3. Separate heuristic checks scan the raw URL for non-HTTPS, <code>@</code>, keywords, subdomains, and shorteners.</p>"
            "</div></div>",
            unsafe_allow_html=True,
        )
    with col_cant:
        st.markdown(
            f'<div class="grad-shell grad-shell-hover corner-marks td-reveal td-d2">{CORNER_MARKERS_HTML}'
            '<div class="grad-inner td-overview-inner">'
            '<div class="mono-rail"><span>LIM // SCOPE</span><span class="mono-rail-muted">OFFLINE ONLY</span></div>'
            "<h3>What This App Can't Do</h3>"
            "<p>• It <strong>never opens or fetches</strong> the target URL, so it cannot read page HTML or login forms.</p>"
            "<p>• It does <strong>not</strong> query WHOIS domain age, TLS certificates, or live blocklists.</p>"
            "<p>• Short, clean-looking lookalike domains can pass host-only counts—treat no domain signs found as not a guarantee.</p>"
            "</div></div>",
            unsafe_allow_html=True,
        )


def main():
    """Render the single-page Phishing URL Detector Streamlit interface."""
    st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")
    load_css()

    # Load model artifacts first so the header reflects the real model load state
    artifacts, load_error = safe_load_artifacts()
    if artifacts is not None:
        status_badge_html = (
            '<span class="td-status-pill-header">'
            '<span class="td-status-dot" aria-hidden="true"></span>'
            "<span>MODELS READY</span>"
            "</span>"
        )
    else:
        status_badge_html = (
            '<span class="td-status-pill-header td-status-offline">'
            "<span>MODELS NOT LOADED</span>"
            "</span>"
        )

    # Top framed header with corner square markers and live model status badge
    st.markdown(
        f'<div class="grad-shell corner-marks">{CORNER_MARKERS_HTML}'
        '<div class="grad-inner">'
        '<div class="mono-rail">'
        "<span>SYS // URL THREAT ANALYZER</span>"
        "<span>TEXT-ONLY • NEVER VISITS SITE</span>"
        "</div>"
        '<div class="td-header-row">'
        "<div>"
        '<h1 class="td-title">Phishing URL Detector</h1>'
        '<p class="td-subtitle">'
        "Analyze pasted URLs with domain-only ML classification and raw-URL warning heuristics."
        "</p>"
        "</div>"
        f"{status_badge_html}"
        "</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )

    if artifacts is None:
        st.error(
            f"Could not load saved model files ({load_error}). "
            "Check that `models/exp_b2/` exists and try again."
        )
        render_footer()
        return

    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""
    if "run_check" not in st.session_state:
        st.session_state["run_check"] = False

    col_ex1, col_ex2, col_spacer = st.columns([1.2, 1.2, 4.6], gap="medium")
    with col_ex1:
        if st.button("Try Safe URL (with path)", width="stretch"):
            st.session_state["url_input"] = SAFE_EXAMPLE_URL
            st.session_state["run_check"] = True
    with col_ex2:
        if st.button("Try Phishing Example", width="stretch"):
            st.session_state["url_input"] = PHISHING_EXAMPLE_URL
            st.session_state["run_check"] = True
    _ = col_spacer

    col_input, col_submit = st.columns([5.6, 1.0], gap="medium")
    with col_input:
        url_text = st.text_input(
            "Paste a URL (including http:// or https://)",
            key="url_input",
            placeholder="https://www.dawn.com/news",
            label_visibility="collapsed",
        )
    with col_submit:
        if st.button("Check URL", type="primary", width="stretch"):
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
    top_tlds = artifacts["top_tlds"]
    thresholds = artifacts["thresholds"]

    # Real scan sequence with brief pauses so each step is visible before collapsing
    with st.status("Scanning URL text...", expanded=True) as scan_status:
        scan_status.write("1/4 Normalizing host...")
        normalized_host = extractor.normalize_host(clean_url)
        time.sleep(0.25)

        scan_status.write(f"2/4 Extracting {len(feature_names)} host + TLD features...")
        host_features = extractor.extract_host_tld_features(clean_url, top_tlds)
        time.sleep(0.25)

        scan_status.write("3/4 Scaling features with training StandardScaler...")
        row_df = pd.DataFrame([host_features], columns=feature_names)
        row_scaled = scaler.transform(row_df)
        time.sleep(0.25)

        scan_status.write("4/4 Running Naive Bayes, kNN, and MLP...")
        predictions = {}
        for name, model in models.items():
            class1_idx = list(model.classes_).index(1)
            phish_prob = float(model.predict_proba(row_scaled)[0][class1_idx])
            threshold = float(thresholds[name])
            pred_label = 1 if phish_prob >= threshold else 0
            predictions[name] = (pred_label, phish_prob)
        time.sleep(0.25)

        scan_status.update(
            label=f"Scan complete ({normalized_host})",
            state="complete",
            expanded=False,
        )

    best_label, best_prob = predictions[best_model_name]
    warnings = extractor.explain(clean_url)
    flagged_count = sum(1 for lbl, _ in predictions.values() if lbl == 1)
    any_secondary_flag = flagged_count > 0

    # Row 1 (Asymmetrical 8:4 split): Verdict (left) and Raw URL Heuristics (right)
    row1_left, row1_right = st.columns([8, 4], gap="medium")

    with row1_left:
        if best_label == 1:
            verdict_cls = "td-verdict-danger"
            glow_cls = "td-verdict-glow-danger"
            pill_cls = "td-pill-danger"
            badge_text = "HIGH RISK • PHISHING"
            headline = "Phishing"
            meta_text = (
                f"{best_prob * 100:.1f}% phishing probability (primary model: {best_model_name}). "
                "This app checks the domain text only."
            )
        elif any_secondary_flag or warnings:
            verdict_cls = "td-verdict-warn"
            glow_cls = "td-verdict-glow-warn"
            pill_cls = "td-pill-warn"
            badge_text = "CAUTION • CHECK WARNINGS"
            headline = "No phishing signs found in the domain (not a guarantee)"
            meta_text = (
                f"{flagged_count} of 3 models flagged this domain as phishing "
                f"({best_prob * 100:.1f}% phishing probability; primary model: {best_model_name}). "
                "This app checks the domain text only."
            )
        else:
            verdict_cls = "td-verdict-safe"
            glow_cls = "td-verdict-glow-safe"
            pill_cls = "td-pill-safe"
            badge_text = "LEGITIMATE • NO WARNINGS"
            headline = "No phishing signs found in the domain (not a guarantee)"
            meta_text = (
                f"{flagged_count} of 3 models flagged this domain as phishing "
                f"({best_prob * 100:.1f}% phishing probability; primary model: {best_model_name}). "
                "This app checks the domain text only."
            )

        pulse_cls = " td-verdict-pulse" if any_secondary_flag else ""

        st.markdown(
            f'<div class="grad-shell grad-shell-hover corner-marks td-reveal td-d1 {glow_cls}{pulse_cls}">{CORNER_MARKERS_HTML}'
            '<div class="grad-inner">'
            f'<div class="mono-rail"><span>SYS // DOMAIN VERDICT</span><span class="mono-rail-muted">HOST: {escape(normalized_host)}</span></div>'
            f'<div class="{verdict_cls}">'
            f'<span class="td-status-pill {pill_cls}">{escape(badge_text)}</span>'
            f'<p class="td-verdict-headline">{escape(headline)}</p>'
            f'<p class="td-verdict-meta">{escape(meta_text)}</p>'
            "</div>"
            '<div class="td-scope-note">'
            f"<strong>Scope split:</strong> ML evaluates the normalized host "
            f"(<code>{escape(normalized_host)}</code>) only; Raw URL Heuristics inspect the full string."
            "</div>"
            "</div></div>",
            unsafe_allow_html=True,
        )

    with row1_right:
        if warnings:
            rows_html = "".join(
                f'<div class="td-warn-row">{escape(w)}</div>' for w in warnings
            )
        else:
            rows_html = (
                '<div class="td-warn-row td-warn-clean">'
                "No obvious raw-URL red flags detected."
                "</div>"
            )
        st.markdown(
            '<div class="td-warn-panel td-reveal td-d2">'
            f'<div class="mono-rail"><span>RAW // URL HEURISTICS</span><span class="mono-rail-muted">{len(warnings)} FLAGS</span></div>'
            f"{rows_html}"
            "</div>",
            unsafe_allow_html=True,
        )

    # Row 2 (3-column equal split): Naive Bayes, kNN, and MLP (Primary) with animated bars
    render_mono_rail("MOD // 3-MODEL ENSEMBLE", f"PRIMARY: {best_model_name}", "td-reveal td-d3")
    model_cols = st.columns(len(models), gap="medium")
    for col, (name, (pred_label, phish_prob)) in zip(model_cols, predictions.items()):
        verdict_text = (
            "Phishing"
            if pred_label == 1
            else "No phishing signs found in the domain (not a guarantee)"
        )
        is_primary = name == best_model_name
        status_cls = "td-model-danger" if pred_label == 1 else "td-model-safe"
        shell_cls = (
            "grad-shell grad-shell-primary grad-shell-hover td-reveal td-d3"
            if is_primary
            else "grad-shell grad-shell-hover td-reveal td-d3"
        )
        inner_cls = (
            f"grad-inner grad-inner-primary td-model-inner {status_cls}"
            if is_primary
            else f"grad-inner td-model-inner {status_cls}"
        )
        prob_cls = "td-prob-danger" if pred_label == 1 else "td-prob-safe"
        fill_cls = "td-prob-fill-danger" if pred_label == 1 else "td-prob-fill-safe"
        bar_pct = max(0.0, min(100.0, phish_prob * 100.0))
        primary_badge = '<span class="td-primary-badge">Primary</span>' if is_primary else ""
        with col:
            st.markdown(
                f'<div class="{shell_cls}">'
                f'<div class="{inner_cls}">'
                '<div class="td-model-top">'
                f'<span class="td-model-name">{escape(name)}</span>'
                f"{primary_badge}"
                "</div>"
                f'<div class="td-model-verdict">{escape(verdict_text)}</div>'
                f'<div class="td-model-prob {prob_cls}">{phish_prob * 100:.1f}% phishing</div>'
                '<div class="td-prob-track">'
                f'<div class="td-prob-fill {fill_cls}" style="width: {bar_pct:.1f}%;"></div>'
                "</div>"
                "</div></div>",
                unsafe_allow_html=True,
            )

    # Row 3 (Asymmetrical 7:5 split): Chart (left) and Extracted Features table (right)
    row3_left, row3_right = st.columns([7, 5], gap="medium")
    with row3_left:
        render_mono_rail("PLT // HOST FEATURE PROFILE", "VS. CLASS AVERAGES", "td-reveal td-d4")
        fig = plot_host_vs_class_averages(host_features, class_means)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with row3_right:
        render_mono_rail("VEC // EXTRACTED FEATURES", f"{len(feature_names)} HOST + TLD INPUTS", "td-reveal td-d5")
        feat_table = pd.DataFrame(
            {"Feature": list(host_features.keys()), "Value": list(host_features.values())}
        )
        st.dataframe(feat_table, hide_index=True, width="stretch")

    render_footer()


if __name__ == "__main__":
    main()
