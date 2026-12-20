# Phishing URL Detector

A Streamlit web app and machine learning project that checks whether a pasted URL looks suspicious or safe based **only on the text of the URL**. It never fetches, opens, or downloads the webpage, so you can test shady links safely as plain text.

I built this as a course ML project comparing **Gaussian Naive Bayes**, **k-Nearest Neighbors (kNN)**, and an **MLP Neural Network** on the UCI **PhiUSIIL** dataset.

---
## Live App
[https://fishing-url-detector.streamlit.app/](https://fishing-url-detector.streamlit.app/)
## Features

- **Single-page Streamlit UI (`app.py`):** Paste any URL (or click one of the two demo buttons) to get a verdict with phishing probability.
- **3-model side-by-side comparison:** See what Naive Bayes, kNN, and MLP each predict for the same domain.
- **Plain-English warning signs:** Separate rule-based checks on the raw URL (`http://` instead of `https://`, `@` tricks, suspicious words like `login`/`verify`, long paths, extra subdomains, link shorteners, IP addresses, Punycode `xn--`).
- **Feature comparison chart:** A Matplotlib bar chart showing how the URL's host features compare against average legitimate and phishing domains.
- **Input validation:** Handles empty input, spaces, missing `http://`/`https://`, and malformed inputs without crashing.

---

## UI Design

The app uses a **Monochrome Tech Dark + 1px Border Gradient** interface (`#07080A` canvas, `#0D1014` panel surfaces, `#F0F2F5` primary text, hairline `1px` borders, corner square markers, and semantic accents `#34D399` safe / `#F87171` danger / `#FBBF24` caution). Base Streamlit theme colors live in `.streamlit/config.toml`, custom CSS rules live in `assets/style.css`, and the matching Matplotlib chart styling lives in `src/plots.py`. The `design/` reference folder is gitignored and never read at runtime.

---

## Dataset

- **Source:** [PhiUSIIL Phishing URL (Website) — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website)
- **Size:** `235,795` URLs (`134,850` legitimate, `100,945` phishing).
- **Label convention:** In the raw CSV, `1 = legitimate` and `0 = phishing`. In `src/data.py`, we flip this to `is_phishing` (`1 = phishing`, `0 = legitimate`) so phishing is the positive class for Precision, Recall, and F1.
- **Text-only rule:** We drop the 53 HTML/page-based columns and extract our own features from the URL string alone. Because the CSV is ~54 MB, `data/` is gitignored—download it from the UCI link above if you want to re-run training.

---

## Dataset Bias and Experiments

While testing the first version of the app, I noticed a big problem: typing `https://example.com` or `https://hec.gov.pk` was getting flagged as **phishing** (`97.8%–99.8%` probability), while `https://www.hec.gov.pk` passed as safe, and `https://www.dawn.com/news` got flagged as phishing.

Checking the dataset in `src/bias_check.py` explained why:

| Class in PhiUSIIL | Has `www.` | Has a path | Uses HTTPS | Non-`www` subdomain |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate (`134,850`)** | `100.00%` | `0.00%` | `100.00%` | `14.82%` |
| **Phishing (`100,945`)** | `41.35%` | `59.86%` | `48.74%` | `56.74%` |

Every single legitimate row in PhiUSIIL was collected as an `https://www.` homepage with zero path. So our first models (**Experiment A**, using 14 raw-URL features) learned *how the dataset was collected* instead of what real phishing looks like.

To fix this honestly without hiding behind UI notes, I ran two experiments:

- **Experiment A (Frozen baseline, `models/exp_a/`):** All 14 raw-URL features (including HTTPS, path length, query chars, subdomains, `@`, keywords).
- **Experiment B (Debiased 9-feature baseline, `models/exp_b/` — superseded by Experiment B2 in `app.py`):**
  1. `normalize_host()` lowercases the URL, discards scheme, port, `user@`, path, query, and fragment, and strips a leading `www.`.
  2. Trains on **9 host-only features** (`host_length`, `dot_count`, `hyphen_count`, `digit_count`, `digit_ratio`, `special_char_count`, `has_ip`, `has_punycode`, `tld_length`).
  3. **Deduplicates by normalized host** (`235,795` → `219,036` rows; dropped `58` conflicting hosts that appeared with both labels and `16,600` duplicate-host rows) so the same normalized hostname never leaks between train and test *(note: sibling subdomains of the same parent domain can still appear across splits—examined directly in Batch B3)*.
  4. Keeps raw-URL checks (`https`, `path_length`, `@`, `keywords`, `subdomains`, `shorteners`) strictly in the `explain()` warning panel.

### Results Comparison

**1. PhiUSIIL 5-Run Evaluation (50,000 stratified sample, seeds `0–4`, `mean ± std`):**

| Experiment | Model | Accuracy | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Exp A (Raw URL)** | Naive Bayes | `0.9919 ± 0.0011` | `0.9955 ± 0.0010` | `0.9856 ± 0.0018` | `0.9905 ± 0.0013` |
| **Exp A (Raw URL)** | kNN | `0.9974 ± 0.0004` | `0.9992 ± 0.0004` | `0.9946 ± 0.0007` | `0.9969 ± 0.0004` |
| **Exp A (Raw URL)** | MLP | `0.9977 ± 0.0002` | `0.9995 ± 0.0002` | `0.9952 ± 0.0007` | `0.9974 ± 0.0003` |
| **Exp B (Host-Only)** | Naive Bayes | `0.7466 ± 0.0026` | `0.9388 ± 0.0042` | `0.3650 ± 0.0068` | `0.5256 ± 0.0072` |
| **Exp B (Host-Only)** | kNN | `0.7963 ± 0.0103` | `0.7967 ± 0.0364` | `0.6342 ± 0.0182` | `0.7055 ± 0.0083` |
| **Exp B (Host-Only)** | MLP | `0.8214 ± 0.0026` | `0.9061 ± 0.0117` | `0.5980 ± 0.0162` | `0.7203 ± 0.0082` |

**2. Held-Out Realistic Smoke Test (`45` URLs: `25` varied legitimate URLs + `20` phishing-feed URLs — directional sanity check, `1` phishing URL = `5.0` recall points):**

| Experiment | Model | Accuracy | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Exp A (Raw URL)** | Naive Bayes | `0.6889` | `0.5882` | `1.0000` | `0.7407` |
| **Exp A (Raw URL)** | kNN | `0.5333` | `0.4878` | `1.0000` | `0.6557` |
| **Exp A (Raw URL)** | MLP | `0.5333` | `0.4878` | `1.0000` | `0.6557` |
| **Exp B (Host-Only)** | Naive Bayes | `0.6222` | `1.0000` | `0.1500` | `0.2609` |
| **Exp B (Host-Only)** | kNN | `0.5111` | `0.3750` | `0.1500` | `0.2143` |
| **Exp B (Host-Only)** | MLP | `0.5111` | `0.3750` | `0.1500` | `0.2143` |

**What this taught me:**
- Experiment A's `99.8%` PhiUSIIL score fell apart on normal websites: kNN and MLP falsely flagged **21 out of 25 legitimate URLs** (including `google.com`, `github.com`, `hec.gov.pk`, and `www.dawn.com/news`).
- Experiment B fixed that false-alarm problem (**0/25** false positives on Naive Bayes, **5/25** on kNN/MLP), so `hec.gov.pk`, `www.hec.gov.pk`, and `www.dawn.com/news` all work properly.
- At the same time, Experiment B only caught `3/20` (`Recall = 0.15`) of the phishing-feed URLs (`allegrolokalnie.*.lat/.cfd` with digit-heavy subdomains) and missed clean-looking typosquatting domains like `monespacevideos.com` or `brt-rzx.eu.cc`. A domain-text ML model alone cannot catch convincing lookalike words without WHOIS domain age, blocklists, or inspecting the webpage itself.

---

## Experiments

Across the project we ran three progressive ML experiments (saving all artifacts separately so earlier baselines remain intact):

1. **Experiment A (`models/exp_a/`, frozen baseline):** 14 raw-URL features (`99.7%` PhiUSIIL F1, but broke on real URLs due to collection bias).
2. **Experiment B (`models/exp_b/`, debiased host-only):** 9 host character-count features on deduplicated hosts (`MLP F1 = 0.7203 ± 0.0082` on PhiUSIIL; `23/45` and `F1 = 0.2143` on the realistic smoke test). Ceiling analysis ([src/exp_b2_ceiling.py](src/exp_b2_ceiling.py)) showed an `82.38%` majority-class accuracy ceiling from label collisions across those 9 counts.
3. **Experiment B2 (`models/exp_b2/`, active in `app.py`):** Validation-driven tuning (`32k` train / `8k` val, `10k` test & realistic set held out):
   - Kept **B1 (`9` host features + Top-20 one-hot TLDs + `tld_other`)** selected strictly on training rows, paired with validation-chosen thresholds (`Naive Bayes: 0.05`, `kNN: 0.50`, `MLP: 0.30`).
   - Rejected text-shape batch `B2` / `B2-lite` after a 3-seed validation check showed `< +0.01` tuned F1 gain (`+0.0041` / `+0.0047`).
   - **Final 5-run PhiUSIIL test F1:** `NB 0.6004 ± 0.0034`, `kNN 0.7395 ± 0.0037`, `MLP 0.7498 ± 0.0049`.
   - **Realistic smoke test (`45` URLs):** MLP improved from `23/45` (`F1 = 0.2143`) to `33/45` (`F1 = 0.7000`), catching `14/20` phishing URLs. Because this small hand-curated set has only `20` phishing URLs (`11` from one `brt-rz*.eu.cc` campaign), it acts as a directional smoke test rather than a broad real-world benchmark.

### Commands to Rerun Each Experiment B2 Script
```bash
python -m src.exp_b2_ceiling
python -m src.exp_b2_thresholds
python -m src.exp_b2_step2_b1
python -m src.exp_b2_step2_b2
python -m src.exp_b2_step2_compare_b2
python -m src.exp_b2_step2_b3
python -m src.exp_b2_step3_eval
python -m src.exp_b2_save_models
```

---

## Project Structure

```text
phishing-url-detector/
├── .streamlit/
│   └── config.toml          # Base Streamlit dark theme colors
├── assets/
│   └── style.css            # Monochrome tech-dark + 1px border gradient styles
├── app.py                   # Single-page Streamlit web app (uses models/exp_b2/)
├── tests_quick.py           # Unit checks for normalization, shared B2 features, validation, models
├── requirements.txt         # Python dependencies (CSS tested on streamlit==1.67.0)
├── notes.md                 # Learning log and phase-by-phase notes
├── src/
│   ├── data.py              # Load PhiUSIIL CSV, flip labels, dedupe by host, load realistic set
│   ├── features.py          # URLFeatureExtractor (Exp A, Exp B, shared Exp B2 host+TLD, explain())
│   ├── models.py            # ModelTrainer (50k stratified sample, train-only StandardScaler)
│   ├── evaluate.py          # Evaluator (5-seed evaluation, permutation importance, joblib save)
│   ├── plots.py             # Matplotlib charts for exploration, evaluation, and Streamlit
│   ├── bias_check.py        # Reproduce PhiUSIIL collection bias
│   ├── freeze_exp_a.py      # Save frozen Experiment A baseline
│   ├── train_exp_b.py       # Leakage check + 5-seed Experiment B training
│   ├── compare_experiments.py # Compare Exp A vs B on PhiUSIIL & realistic URLs
│   ├── tune_mlp.py          # Validation-carved 6-version MLP tuning experiment
│   └── exp_b2_*.py          # Ceiling, thresholds, feature batches (B1/B2/B3), Step 3 & model saver
├── models/
│   ├── exp_a/               # Frozen Experiment A models and scaler
│   ├── exp_b/               # Previous 9-feature Experiment B models and scaler
│   └── exp_b2/              # Active Experiment B2 models, Top-20 TLDs, and tuned thresholds
├── plots/                   # Phase 3 & Phase 5 charts and CSVs
└── results/                 # Bias check, Exp A/B/B2 CSV tables, and PNG charts
```

---

## Setup & How to Run

### 1. Clone and install dependencies
```bash
git clone <https://github.com/HashimMatloob/phishing-url-detector.git>
cd phishing-url-detector
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Streamlit web app
Saved Experiment B2 (`B1 Top 20 TLDs`) models, TLD list, and tuned thresholds are already in `models/exp_b2/`, so you can launch the app immediately:
```bash
streamlit run app.py
```

### 3. Run the quick tests
```bash
python tests_quick.py
```

### 4. Re-run training and experiments (optional)
If you want to rebuild the features and retrain from scratch, first download `PhiUSIIL_Phishing_URL_Dataset.csv` from the UCI link above into `data/`, then run:
```bash
python -m src.data
python -m src.bias_check
python -c "from src.features import build_and_save_features, build_and_save_host_features; build_and_save_features(); build_and_save_host_features()"
python -m src.train_exp_b
python -m src.compare_experiments
python -m src.exp_b2_save_models
```
