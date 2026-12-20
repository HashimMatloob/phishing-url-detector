"""Quick smoke tests for host normalization, shared B2 features, validation, and models."""

import json
from pathlib import Path

import joblib
import pandas as pd

from app import validate_url
from src.data import load_realistic_test_urls
from src.features import URLFeatureExtractor


def test_normalize_host():
    ex = URLFeatureExtractor()
    assert ex.normalize_host("https://www.Example.com/a?b=1") == "example.com"
    assert ex.normalize_host("https://example.com") == "example.com"
    assert ex.normalize_host("www.wikipedia.org") == "wikipedia.org"
    assert (
        ex.normalize_host("http://user:pass@www.wikipedia.org:8080/wiki/Python#top")
        == "wikipedia.org"
    )
    assert ex.normalize_host("") == ""
    assert ex.normalize_host("   ") == ""
    assert ex.normalize_host(None) == ""
    assert ex.normalize_host("http://[bad-ipv6") == ""


def test_extract_host_features_and_warnings():
    ex = URLFeatureExtractor()
    empty_feats = ex.extract_host_features("")
    assert list(empty_feats.keys()) == ex.host_feature_names
    assert empty_feats["host_length"] == 0
    assert empty_feats["digit_ratio"] == 0.0
    assert ex.explain("") == ["URL is empty."]
    assert ex.explain(None) == ["URL is empty."]
    assert ex.explain("http://[bad") == ["Connection is not HTTPS."]
    assert isinstance(ex.extract("http://[bad"), dict)

    assert ex.extract_host_features("https://www.hec.gov.pk") == ex.extract_host_features(
        "https://hec.gov.pk/english/services/"
    )
    warnings = ex.explain("http://paypal.secure-login.xyz/verify")
    assert any("HTTPS" in w for w in warnings)
    assert any("login" in w for w in warnings)


def test_app_validation():
    _, err_empty = validate_url("")
    assert err_empty is not None
    _, err_space = validate_url("https://bad url.com")
    assert err_space is not None
    _, err_scheme = validate_url("dawn.com/news")
    assert err_scheme is not None
    _, err_bracket = validate_url("http://[bad")
    assert err_bracket is not None
    _, err_port = validate_url("http://example.com:99999/login")
    assert err_port is not None
    _, err_dot_com = validate_url("https://.com")
    assert err_dot_com is not None
    _, err_underscore = validate_url("https://exa_mple.com")
    assert err_underscore is not None
    _, err_leading_hyphen = validate_url("https://-example.com")
    assert err_leading_hyphen is not None
    clean, err_ok = validate_url("  https://www.dawn.com/news  ")
    assert err_ok is None
    assert clean == "https://www.dawn.com/news"


def test_exp_b_models_preserved():
    models_dir = Path("models") / "exp_b"
    scaler = joblib.load(models_dir / "scaler.joblib")
    feature_names = joblib.load(models_dir / "feature_names.joblib")
    knn = joblib.load(models_dir / "knn.joblib")
    mlp = joblib.load(models_dir / "mlp.joblib")

    ex = URLFeatureExtractor()
    df_a = pd.DataFrame([ex.extract_host_features("https://hec.gov.pk")], columns=feature_names)
    df_b = pd.DataFrame(
        [ex.extract_host_features("https://www.hec.gov.pk/english/services/")],
        columns=feature_names,
    )
    prob_a = float(mlp.predict_proba(scaler.transform(df_a))[0][1])
    prob_b = float(mlp.predict_proba(scaler.transform(df_b))[0][1])
    assert abs(prob_a - prob_b) < 1e-9
    assert int(knn.predict(scaler.transform(df_a))[0]) == 0

    realistic_df = load_realistic_test_urls()
    assert len(realistic_df) >= 25


def test_exp_b2_shared_features_and_models():
    models_dir = Path("models") / "exp_b2"
    scaler = joblib.load(models_dir / "scaler.joblib")
    feature_names = joblib.load(models_dir / "feature_names.joblib")
    top_tlds = json.loads((models_dir / "top_tlds.json").read_text(encoding="utf-8"))
    thresholds = json.loads((models_dir / "thresholds.json").read_text(encoding="utf-8"))
    mlp = joblib.load(models_dir / "mlp.joblib")

    assert len(top_tlds) == 20
    assert len(feature_names) == 30
    assert thresholds == {"Naive Bayes": 0.05, "kNN": 0.5, "MLP": 0.3}

    ex = URLFeatureExtractor()
    dawn_feats = ex.extract_host_tld_features("https://www.dawn.com/news", top_tlds)
    assert list(dawn_feats.keys()) == feature_names
    assert dawn_feats["tld_com"] == 1
    assert dawn_feats["tld_other"] == 0

    eucc_feats = ex.extract_host_tld_features("https://www.brt-rzc.eu.cc/it/", top_tlds)
    assert eucc_feats["tld_other"] == 1
    assert sum(eucc_feats[f"tld_{t}"] for t in top_tlds) == 0

    df_a = pd.DataFrame([ex.extract_host_tld_features("https://hec.gov.pk", top_tlds)], columns=feature_names)
    df_b = pd.DataFrame(
        [ex.extract_host_tld_features("https://www.hec.gov.pk/english/services/", top_tlds)],
        columns=feature_names,
    )
    prob_a = float(mlp.predict_proba(scaler.transform(df_a))[0][1])
    prob_b = float(mlp.predict_proba(scaler.transform(df_b))[0][1])
    assert abs(prob_a - prob_b) < 1e-9


if __name__ == "__main__":
    test_normalize_host()
    test_extract_host_features_and_warnings()
    test_app_validation()
    test_exp_b_models_preserved()
    test_exp_b2_shared_features_and_models()
    print("All quick tests passed!")
