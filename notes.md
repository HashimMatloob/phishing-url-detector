# Learning Log & Project Workflow (`notes.md`)

This file tracks the complete project workflow, step-by-step code explanations (line by line), experiments ("break it on purpose"), and key takeaways for the report and viva.

---

## Complete Project Workflow (Big Picture)

There are **two connected pipelines** in this project:

1. **Offline Training Pipeline** (run when training/updating models):
   `PhiUSIIL Dataset CSV` → keep `URL` & `label` → flip label (`phishing = 1`, `legitimate = 0`) → `URLFeatureExtractor` → stratified 80/20 train/test split → fit `StandardScaler` on train only → train **GaussianNB**, **kNN**, and **MLPClassifier** → evaluate over 5 seeds (0–4) → save scaler, models, and feature order in `models/`.

2. **Live Prediction Pipeline** (inside Streamlit `app.py`):
   `Pasted URL` → **same** `URLFeatureExtractor` (numerical features + plain-language warnings) → **same** saved `StandardScaler` → saved model(s) → `Verdict + Probability` + `Matplotlib comparison chart` + `3-model side-by-side predictions`.

### Phase Roadmap
- **Phase 0:** Setup (`venv`, packages, GitHub repo, `.gitignore`, `README.md`) — **Done**
- **Phase 1:** Python basics on URLs (variables, strings, functions, loops, dicts, `urllib.parse`) — **Current**
- **Phase 2:** Meet the data with `pandas` (PhiUSIIL dataset, class counts, flipping labels)
- **Phase 3:** Build `src/features.py` (`URLFeatureExtractor` class, ~14 features, histograms)
- **Phase 4:** First models (`GaussianNB`, `KNeighborsClassifier`, `MLPClassifier` on 50k sample)
- **Phase 5:** Proper evaluation (5 seeds, mean ± std, charts, `joblib` saving)
- **Phase 6:** Streamlit web app (`app.py`)
- **Phase 7:** Real-world testing (20–30 own URLs) & OOP cleanup
- **Phase 8:** Final GitHub repo (`README.md`, `requirements.txt`, fresh-clone test)
- **Phase 9:** Report, architecture diagram, annotated screenshots & viva prep

---

## Phase 1: Python Basics, Learned on URLs

**Goal:** Get comfortable with Python by writing small functions that describe a URL string.

### Step 1: First URL Inspection Script

**Workflow for Step 1:**
1. Store a sample suspicious URL as a Python string variable.
2. Measure its total character length (`len`).
3. Count how many dots `.` appear in it (`.count()`).
4. Check whether the `@` symbol exists anywhere inside it (`in` operator).
5. Run the script in the virtual environment and verify the terminal output.
6. "Break it on purpose" (test edge cases like an empty string `""`, a URL with `@`, or extra dots) to observe how Python behaves.

#### Line-by-Line Explanation (Step 1 Code)

```python
url = 'http://secure-login.paypal.verify-account.xyz/update?id=48291'
print(len(url))
print(url.count('.'))
print('@' in url)
```

* **Line 1:** `url = 'http://secure-login.paypal.verify-account.xyz/update?id=48291'`
  * Creates a variable named `url` and assigns it a string (`str`) containing a sample phishing-style URL.
  * Quotes (`'...'`) tell Python this is plain text, not code or a number.
* **Line 2:** `print(len(url))`
  * `len(url)` is a built-in Python function that counts the total number of characters in the string `url` (including `http://`, dots, slashes, digits, `?`, `=`, etc.).
  * `print(...)` displays that integer result (`61` for this URL) in the terminal.
  * *Why it matters for phishing:* Phishing URLs are often abnormally long to hide deceptive subdomains or parameters.
* **Line 3:** `print(url.count('.'))`
  * `.count('.')` is a **string method** (a function attached to string objects) that counts how many times the substring `'.'` appears in `url`.
  * For this sample URL, there are `3` dots (`secure-login.paypal.verify-account.xyz`).
  * *Why it matters for phishing:* More dots usually indicate multiple nested subdomains (e.g., mimicking `paypal` as a subdomain instead of the true domain).
* **Line 4:** `print('@' in url)`
  * `'@' in url` uses the membership operator `in` to check if the character `'@'` exists anywhere inside `url`.
  * It evaluates to a **boolean** (`True` or `False`). Here it prints `False`.
  * *Why it matters for phishing:* In URL syntax (`http://user@real-host.com`), browsers treat the text before `@` as userinfo and navigate to the domain *after* `@`—a classic trick to disguise the real destination.

#### What We Observed / Broke (Step 1 Run)
* **Script created:** `phase1_basics.py`
* **Output on sample URL:** `61`, `3`, `False`
* **Edge cases tested ("break it on purpose"):**
  * Empty string `''` → `0`, `0`, `False` (doesn't crash, which means our future app must explicitly reject empty inputs instead of treating them as "0-length safe URLs").
  * `'http://google.com@evil.xyz'` → `26`, `2`, `True` (confirmed `'@' in url` flips to `True`).
  * Non-string `url = 12345` → `TypeError: object of type 'int' has no len()` (reminds us to ensure inputs are valid strings before extracting features, e.g., in Pandas if a row has `NaN`).

---

### Step 2: One Function Per Feature (6 Starter Features)

**Workflow for Step 2:**
1. Wrap each URL measurement inside its own reusable Python function (`def ...`) so we can call them on any URL.
2. Return numeric values (`int`) for every feature (`1` or `0` instead of `True` or `False`) because ML models require numeric inputs.
3. Guard the test execution block with `if __name__ == '__main__':` so importing these functions elsewhere doesn't automatically print test output.
4. Run the script on the sample URL and test tricky edge cases (uppercase `HTTPS://`, `https://` hidden in the path, and `https-login.xyz`).

#### Line-by-Line Explanation (Step 2 Code in `phase1_basics.py`)

* **`def get_url_length(url):`** → **`return len(url)`**
  * Defines a function taking one input (`url`) and returning its total character count.
* **`def count_dots(url):`** → **`return url.count('.')`**
  * Counts every `.` in the entire URL string.
* **`def has_at_symbol(url):`**
  * `if '@' in url: return 1` / `return 0`
  * Converts the boolean check (`True`/`False`) into `1` or `0` for ML compatibility.
* **`def count_hyphens(url):`** → **`return url.count('-')`**
  * Counts `-` characters in the URL. *(Note: later in Step 4 / Phase 3 we will refine this to count hyphens specifically in the hostname, since normal article paths often contain hyphens.)*
* **`def uses_https(url):`**
  * `if url.lower().startswith('https://'): return 1` / `return 0`
  * `.lower()` makes the check case-insensitive (`HTTPS://` still counts as HTTPS).
  * Checking `'https://'` instead of `'https'` prevents a fake domain like `https-login.xyz` from being mistaken for HTTPS, and `.startswith(...)` ensures `http://evil.xyz/https://paypal.com` returns `0`.
* **`def count_digits(url):`**
  * `digits = 0` initializes a counter variable before the loop.
  * `for ch in url:` iterates through the string one character (`ch`) at a time.
  * `if ch.isdigit():` checks if `ch` is `'0'`–`'9'`, and `digits += 1` increments the counter.
  * `return digits` sends back the final count (`5` for `48291` in the sample URL).
* **`if __name__ == '__main__':`**
  * Python sets `__name__` to `'__main__'` only when the file is run directly (`python phase1_basics.py`), and to `'phase1_basics'` when imported by another file. This keeps test prints isolated to direct runs.

#### What We Observed / Broke (Step 2 Run)
* **Output on sample URL (`http://secure-login.paypal.verify-account.xyz/update?id=48291`):**
  * Length: `61`, Dots: `3`, Has `@`: `0`, Hyphens: `2`, Uses HTTPS: `0`, Digits: `5`
* **Edge cases tested:**
  * `'HTTPS://google.com'` → `1` (case-insensitive check works)
  * `'http://evil.xyz/https://paypal.com'` → `0` (`.startswith()` ignores `https://` in the path)
  * `'https-login.xyz'` → `0` (requiring `://` avoids matching domains starting with `https`)

---

### Step 3: 10 URLs List + Feature Dictionary Loop

**Workflow for Step 3:**
1. Combine all 6 Step 2 functions inside a single `extract_basic_features(url)` function that returns a Python dictionary (`dict`) with fixed key names.
2. Create a list (`sample_urls`) of 10 URLs (5 normal-looking, 5 suspicious-looking).
3. Loop through `sample_urls` with `for url in sample_urls:`, call `extract_basic_features(url)`, and print each URL with its feature dictionary.
4. Compare normal vs. suspicious feature profiles and test what breaks if a pasted URL has leading/trailing whitespace.

#### Line-by-Line Explanation (Step 3 Additions in `phase1_basics.py`)

* **`def extract_basic_features(url):`**
  * Calls all 6 helper functions and packs their outputs into a single dictionary (`{key: value, ...}`).
  * Fixed keys (`'url_length'`, `'dot_count'`, `'has_at'`, `'hyphen_count'`, `'uses_https'`, `'digit_count'`) keep the feature order consistent—essential later when building Pandas DataFrames and feeding arrays into scikit-learn.
* **`sample_urls = [...]`**
  * A Python `list` storing 10 URL strings (5 normal sites like Google, GitHub, Wikipedia, Dawn, Python docs; 5 suspicious links using `http://`, IP addresses, `@`, hyphens, digits, and `.xyz`/`.tk`/`.info`).
* **`for url in sample_urls:`**
  * Loops through the list one URL at a time, assigning each string to `url`.
  * `features = extract_basic_features(url)` computes the 6-feature dictionary for that URL.
  * `print(url)` and `print(' ->', features)` display the input and extracted features side by side.

#### What We Observed / Broke (Step 3 Run)
* **Normal vs. suspicious patterns:**
  * Normal URLs all had `uses_https: 1`, `has_at: 0`, `hyphen_count: 0`, and mostly `digit_count: 0` (except `docs.python.org/3/...` which had `digit_count: 1` and `dot_count: 4` because of `urllib.parse.html`).
  * Suspicious URLs triggered multiple flags together (e.g., `192.168.1.45/...` had `9` digits and `4` dots; `google.com@evil-phish-site.ru` had `has_at: 1`; `amazon-support-ticket-8821.info` still had `uses_https: 1`, showing HTTPS alone does not guarantee safety).
* **Edge case broken ("break it on purpose"):**
  * Passing `'  https://google.com  '` (with spaces) produced `url_length: 22` (instead of `18`) and `uses_https: 0` (instead of `1`) because `.startswith('https://')` saw leading spaces first.
  * **Lesson:** Always `.strip()` whitespace from user-pasted URLs before extracting features!

---

### Step 4: Parsing Hostname & Path with `urllib.parse.urlparse`

**Workflow for Step 4:**
1. Import `urlparse` from Python's built-in `urllib.parse` module.
2. Add `parse_url_parts(url)` to split a URL into its structured components and return `(parsed.hostname, parsed.path)`.
3. Print `hostname` and `path` alongside the 6-feature dictionary for all 10 URLs in `sample_urls`.
4. Test `urlparse` edge cases (a URL missing `http://` and a URL containing `@`) to understand how `urlparse` handles real-world tricky strings.

#### Line-by-Line Explanation (Step 4 Additions in `phase1_basics.py`)

* **`from urllib.parse import urlparse`**
  * Imports the `urlparse` function from Python's standard library module `urllib.parse` (no extra `pip install` needed).
* **`def parse_url_parts(url):`**
  * `parsed = urlparse(url)` splits `url` into a `ParseResult` object containing `.scheme`, `.netloc`, `.hostname`, `.path`, `.query`, etc.
  * `return parsed.hostname, parsed.path` returns two values as a tuple:
    * `parsed.hostname`: the host/domain in lowercase, with port and `user@` info stripped out (or `None` if no scheme/`//` was present).
    * `parsed.path`: the path portion after the domain and before `?` (empty string `''` if there is no path, like `https://www.google.com`).
* **`hostname, path = parse_url_parts(url)`**
  * Tuple unpacking: assigns the two returned values directly into `hostname` and `path` on each iteration of the loop.

#### What We Observed / Broke (Step 4 Run)
* **On `sample_urls`:**
  * `https://www.google.com` → `hostname: www.google.com | path: ` (empty path).
  * `http://secure-login.paypal.verify-account.xyz/update?id=48291` → `hostname: secure-login.paypal.verify-account.xyz | path: /update` (`?id=48291` goes into `.query`, not `.path`).
  * `http://google.com@evil-phish-site.ru/signin` → `hostname: evil-phish-site.ru | path: /signin` (`urlparse` reveals the *true* destination host after `@`!).
* **Edge case broken ("break it on purpose"):**
  * `parse_url_parts('google.com/login')` (missing `http://`) returned `(None, 'google.com/login')`!
  * **Lesson:** Without a scheme (`http://` or `https://`), `urlparse` treats the domain as a relative path and sets `hostname = None`. Later in `URLFeatureExtractor` and `app.py`, we must handle missing schemes and `None` hostnames safely (e.g., `parsed.hostname or ''`, and rejecting/normalizing missing schemes in the UI).

### Phase 1 Checkpoint: Passed
* `phase1_basics.py` prints `hostname`, `path`, and the 6-feature dictionary for all 10 URLs.
* All 4 steps of Phase 1 are documented line-by-line in `notes.md`.
* Ready to commit Phase 1 and move to **Phase 2: Meet the data with pandas**.

---

## Phase 2: Meet the Data with `pandas`

**Goal:** Load the real PhiUSIIL dataset (~54 MB), inspect its columns and class counts, flip the labels so `phishing = 1`, and keep only the two columns needed (`URL` and `is_phishing`).

### Step 1: Load & Inspect the Raw Dataset (`src/data.py`)

**Workflow for Step 1:**
1. Create the `src/` package (`src/__init__.py` + `src/data.py`) so data-loading code can be reused across training and evaluation scripts.
2. Define a relative path (`Path("data") / "PhiUSIIL_Phishing_URL_Dataset.csv"`) so the code works across Windows, Linux, and macOS without hard-coded user paths.
3. Load the CSV into a `pandas.DataFrame` using `pd.read_csv(filepath)`.
4. Print `.shape`, `.columns`, `.info()`, and `.head(3)` to inspect rows, column types, missing values, and memory usage.
5. Break it on purpose with a nonexistent path (`data/missing.csv`) to verify how `FileNotFoundError` behaves.

#### Line-by-Line Explanation (Step 1 Code in `src/data.py`)

* **`from pathlib import Path`** / **`import pandas as pd`**
  * `Path` builds OS-independent relative file paths (`/` works cleanly on Linux, macOS, and Windows).
  * `pd` is the standard community alias for `pandas`.
* **`DEFAULT_DATA_PATH = Path("data") / "PhiUSIIL_Phishing_URL_Dataset.csv"`**
  * Stores the default relative path to the dataset CSV in one constant so we never repeat or hard-code paths.
* **`def load_raw_dataset(filepath=DEFAULT_DATA_PATH):`**
  * Defines a reusable function with a default parameter: calling `load_raw_dataset()` uses `DEFAULT_DATA_PATH`, while passing a custom path overrides it.
  * `return pd.read_csv(filepath)` parses the CSV file into a `DataFrame` (2D table) and returns it.
* **`raw_df.shape`** → Tuple `(rows, columns)` showing `(235795, 55)`.
* **`list(raw_df.columns)`** → Prints all 55 column names cleanly as a Python list.
* **`raw_df.info()`** → Prints each column's index, name, non-null count, data type (`str`, `int64`, `float64`), and total DataFrame memory (`115.9 MB`).
* **`raw_df.head(3)`** → Displays the first 3 rows to preview real entries.

#### What We Observed / Broke (Phase 2, Step 1 Run)
* **Shape:** `(235795, 55)` — 235,795 URLs and 55 columns.
* **Missing values:** Every single column has `235795 non-null` rows (0 missing values in the raw CSV!).
* **Why 53 columns must be dropped:** Columns like `LineOfCode`, `HasTitle`, `NoOfImage`, `NoOfCSS`, `NoOfJS`, `HasPasswordField`, and `URLSimilarityIndex` come from downloading/inspecting the webpage or dataset-specific similarity math. Since our detector judges **URL text only** (never visits sites), we will keep only `'URL'` and the flipped `'label'` column in Step 2.
* **Break test (`load_raw_dataset('data/missing.csv')`):** Raised `FileNotFoundError: [Errno 2] No such file or directory: 'data/missing.csv'`, confirming that any user cloning the repo must place the CSV in `data/` before running training.

---

### Step 2: Flip Labels & Clean to 2 Columns (`src/data.py`)

**Workflow for Step 2:**
1. Select only `URL` and `label` from `raw_df` (using `.copy()` so we don't mutate `raw_df`).
2. Flip the label (`1 - df["label"]`) into a new column `is_phishing` so `1 = phishing` and `0 = legitimate` (matching standard ML binary classification where `1` is the positive/target class we want high recall on).
3. Return only `["URL", "is_phishing"]`.
4. Verify class counts before and after flipping, plus check for missing values and duplicate URLs.

#### Line-by-Line Explanation (Step 2 Code in `src/data.py`)

* **`def clean_dataset(raw_df):`**
  * **`df = raw_df[["URL", "label"]].copy()`**
    * Double brackets `[["URL", "label"]]` select a subset of columns as a DataFrame (single brackets `["URL"]` would return a 1D `Series`).
    * `.copy()` creates an independent DataFrame in memory so adding `is_phishing` does not trigger a pandas `SettingWithCopyWarning` or modify `raw_df`.
  * **`df["is_phishing"] = 1 - df["label"]`**
    * Vectorized subtraction across all 235,795 rows at once: raw `1` (legit) becomes `0`, raw `0` (phishing) becomes `1`.
  * **`return df[["URL", "is_phishing"]]`**
    * Drops the original `label` column so only the two clean columns remain.
* **`def load_clean_dataset(filepath=DEFAULT_DATA_PATH):`**
  * Convenience wrapper combining `load_raw_dataset` + `clean_dataset` for Phase 3–5 scripts.
* **`clean_df.isna().sum()`** & **`clean_df["URL"].duplicated().sum()`**
  * `.isna().sum()` counts missing (`NaN`) cells in each column.
  * `.duplicated().sum()` counts repeated URLs in the dataset.

#### What We Observed (Phase 2, Step 2 Run)
* **Shape reduced:** `(235795, 55)` → `(235795, 2)`.
* **Exact Checkpoint Match:**
  * Raw `label`: `1` (legitimate) = `134,850`, `0` (phishing) = `100,945`.
  * Cleaned `is_phishing`: `0` (legitimate) = `134,850`, `1` (phishing) = `100,945`.
* **Missing values:** `0` in `URL` and `0` in `is_phishing`.
* **Duplicate URLs found:** `425` duplicate URLs exist in the raw CSV (worth noting in our report/viva, though we keep the full 235,795 rows here to match the guide's exact checkpoint counts).

---

### Step 3: Inspect Real URLs, `.groupby()`, & Save Sample Row (`src/data.py`)

**Workflow for Step 3:**
1. Filter `clean_df` by class (`is_phishing == 1` vs `is_phishing == 0`) and sample 10 URLs from each with a fixed `random_state=42` so results are reproducible.
2. Compute each URL's character length (`.str.len()`) and group by `is_phishing` (`.groupby("is_phishing")`) to compare count, mean, median, min, and max URL lengths across classes.
3. Print one full sample phishing row from `raw_df` (with key columns) to include in Section 3 (*Dataset description*) of the final report.
4. Record dataset patterns and potential dataset quirks in this learning log.

#### Line-by-Line Explanation (Step 3 Additions in `src/data.py`)

* **`clean_df[clean_df["is_phishing"] == 1]["URL"].sample(n, random_state=random_state)`**
  * `clean_df["is_phishing"] == 1` creates a True/False mask selecting only phishing rows.
  * `["URL"]` pulls just the URL column, and `.sample(10, random_state=42)` picks 10 reproducible random rows.
* **`stats_df["url_length"] = stats_df["URL"].str.len()`**
  * `.str.len()` applies Python's `len()` across every URL string in the column in one vectorized call.
* **`stats_df.groupby("is_phishing")["url_length"].agg(["count", "mean", "median", "min", "max"])`**
  * Splits the rows into two groups (`0` = legitimate, `1` = phishing) and computes summary statistics for `url_length` inside each group.
* **`sample_phish_row = raw_df[raw_df["label"] == 0].iloc[0]`**
  * Filters `raw_df` to phishing rows (`label == 0`) and uses `.iloc[0]` to grab the very first matching row by integer position.

#### What We Observed (Phase 2, Step 3 Run)
* **URL length by class:**
  * **Legitimate (`0`):** `134,850` URLs — mean `27.23`, median `27.0`, min `16`, **max `58`**.
  * **Phishing (`1`):** `100,945` URLs — mean `46.24`, median `34.0`, min `14`, **max `6097`**.
* **Patterns noticed in sampled URLs:**
  * All 10 sampled **legitimate** URLs are short `https://www.<domain>` homepage URLs with no paths (e.g., `https://www.atelierozmoz.be`, `https://www.wausauschools.org`).
  * **Phishing** URLs show much more variety: random hex domains (`http://www.v2cde1b0d66c767a23cfb34c14552836d3.ws`), free-hosting subdomains (`https://jumptruegallery.000webhostapp.com/download-documents`), `@` tricks (`https://leszek.arekhasnik.pl/add/email@example.com`), hyphenated IPs (`https://193-42-33-145.cprapid.com/`), and longer paths—though some phishing URLs also look short (`http://www.soeme.com`) or use `https://`.
* **Important dataset quirk discovered early:**
  * Legitimate URLs in PhiUSIIL have a maximum length of only `58` characters and look mostly like clean homepages! In the real world, legitimate deep links (like news articles or Wikipedia pages) are longer than `58` chars and have paths—so we must watch for this in Phase 3 histograms and Phase 7 real-world testing!
* **Sample raw row for the report (first phishing row):**
  * `URL`: `http://www.teramill.com` | `URLLength`: `22` | `Domain`: `www.teramill.com` | `TLD`: `com` | `NoOfSubDomain`: `1` | `IsHTTPS`: `0` | `LineOfCode`: `2` | `label`: `0` (raw phishing)

### Phase 2 Checkpoint: Passed
* Two-column DataFrame `["URL", "is_phishing"]` has exact counts: **`134,850` legitimate (`0`)** and **`100,945` phishing (`1`)**, `0` missing values.
* `src/data.py` is clean and ready to be imported by Phase 3+.

---

## Phase 3: The Feature Extractor (`src/features.py` & `src/plots.py`)

**Goal:** Turn the Phase 1 functions into a reusable OOP class (`URLFeatureExtractor`), extract all 14 URL-text features across all 235,795 rows, plot class-split histograms, and check for dataset quirks.

### Workflow
1. Define `URLFeatureExtractor` in `src/features.py` with a fixed `FEATURE_NAMES` list so training and the Streamlit app always use the exact same 14 columns in the exact same order.
2. Implement `extract(url)` (returns an ordered dictionary of 14 numbers) and `explain(url)` (returns plain-language warnings using data-driven thresholds).
3. Apply `extract_dataframe` across all 235,795 URLs and save `data/features.csv` (~7.1 MB, took ~4.9 s).
4. Inspect per-class means, medians, quantiles, and single-feature separation rates.
5. Plot overlapping class-split histograms in `src/plots.py` → `plots/phase3_feature_histograms.png`.

### Line-by-Line Explanation (`src/features.py`)

* **`FEATURE_NAMES = [...]`**
  * Fixed list of 14 feature keys (`url_length`, `dot_count`, `has_at`, `domain_hyphens`, `uses_https`, `digit_count`, `has_ip`, `subdomain_count`, `suspicious_keyword_count`, `has_punycode`, `path_length`, `query_param_chars`, `is_shortener`, `special_char_count`).
* **`SUSPICIOUS_KEYWORDS` / `URL_SHORTENERS` / `_IPV4_PATTERN`**
  * Class-level constants: common phishing pressure words (`login`, `verify`, `secure`, `account`, `update`, `bank`), common link shorteners (`bit.ly`, `tinyurl.com`, `t.co`, etc.), and a compiled regex (`re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")`) to detect IPv4 hostnames.
* **`__init__(self, ...)`**
  * Stores `self.feature_names = list(self.FEATURE_NAMES)` and data-driven warning thresholds chosen from legitimate-class quantiles (`max_url_length=50`, `max_dots=3`, `max_domain_hyphens=1`, `max_digits=3`, `max_subdomains=1`, `max_path_length=30`, `max_query_chars=3`, `max_special_chars=8`).
* **`_clean_and_parse(url)` (`@staticmethod`)**
  * Strips whitespace (`str(url).strip()`). If `://` is missing, temporarily prepends `"http://"` only for `urlparse(...)` so `parsed.hostname` is not `None` (remembering what we broke in Phase 1 Step 4!). Note that `uses_https` still checks the original `clean_url.lower().startswith("https://")`, so missing-scheme URLs do not falsely get `uses_https = 1`.
* **`_count_subdomains(cls, hostname)` (`@classmethod`)**
  * Splits `hostname` on `"."`, ignores leading `"www"` (so `https://www.google.com` counts as `0` extra subdomains), and returns `max(len(parts) - 2, 0)`. Returns `0` for IP addresses.
* **`extract(self, url)`**
  * Computes all 14 numeric features and returns them as a Python `dict`.
* **`explain(self, url)`**
  * Checks empty input first; otherwise calls `self.extract(clean_url)` and appends plain-language warnings for every rule triggered.
* **`extract_dataframe(self, urls)`** & **`build_and_save_features(...)`**
  * Runs `self.extract(u)` over a Series of URLs, builds a DataFrame with `columns=self.feature_names`, attaches `is_phishing`, and saves `data/features.csv`.

### Line-by-Line Explanation (`src/plots.py`)
* **`plot_feature_histograms(features_df, columns=..., output_path=...)`**
  * Splits `features_df` into `legit` (`is_phishing == 0`) and `phish` (`is_phishing == 1`).
  * Creates a 2×2 Matplotlib figure (`plt.subplots(2, 2, figsize=(11, 8))`).
  * Clips extreme 99.5th-percentile outliers (`clip(upper=upper)`) so one 6,097-character URL doesn't squash the entire x-axis.
  * Plots normalized (`density=True`) semi-transparent (`alpha=0.6`) histograms so the two unequal class sizes (134,850 vs 100,945) can be compared fairly on the same y-scale.

### What We Observed & Dataset Quirks Discovered (Phase 3 Run)
* **Checkpoint test (`explain('http://paypal.secure-login.xyz/verify')`):**
  * Returned `['Connection is not HTTPS.', 'Contains words often used to pressure users: login, verify, secure.']`.
* **Visible class differences in `plots/phase3_feature_histograms.png`:**
  * `url_length`: Legitimate tightly clusters around 20–40 chars (95th pct = `36`, 99th pct = `40`, max = `58`), while phishing has a heavy right tail past 50–200+.
  * `digit_count`: Legitimate is almost always `0` digits (99th pct = `2`), whereas phishing spreads out across 1–20+ digits (mean `4.338` vs `0.051`).
  * `subdomain_count`: Legitimate centers at `0`, while phishing shifts higher (`mean 0.743` vs `0.162`).
* **Two major single-feature dataset quirks in PhiUSIIL (critical for Viva & Phase 7!):**
  1. **`uses_https == 1`:** **100.00% (`134,850 / 134,850`)** of legitimate URLs in PhiUSIIL use HTTPS, while **48.74%** of phishing URLs also use HTTPS (so any `http://` URL in this dataset is 100% phishing).
  2. **`path_length == 0`:** **100.00% (`134,850 / 134,850`)** of legitimate URLs in PhiUSIIL have `path_length == 0` (root homepages only!), while **59.86%** of phishing URLs have `path_length > 0`.
  * *Why this matters:* Any model trained on PhiUSIIL may achieve very high test accuracy partly by exploiting `path_length == 0` and `uses_https == 1`, even though real-world legitimate websites very frequently have paths (e.g., `/wiki/Python`, `/news`). We will specifically test this on our own URLs in Phase 7!

### Phase 3 Checkpoint: Passed
* `URLFeatureExtractor` and `explain()` work on the checkpoint URL and edge cases (IP, Punycode, shortener, empty string).
* Full feature table saved at `data/features.csv` (`(235795, 15)`).
* Class-split histograms saved at `plots/phase3_feature_histograms.png` and dataset quirks documented.

---

## Phase 4: Your First Models (`src/models.py`)

**Goal:** Build `ModelTrainer` and run one end-to-end comparison of **Gaussian Naive Bayes**, **k-Nearest Neighbors (kNN)**, and **MLP Neural Network** on a shared 50,000-row stratified sample.

### Workflow
1. Load `data/features.csv` and take a **stratified 50,000-row sample** (`sample_seed=42`) so class proportions stay identical (`28,595` legitimate / `21,405` phishing) and kNN stays fast enough for 5-repeat experiments later.
2. Perform an **80/20 stratified train/test split** (`40,000` train / `10,000` test).
3. Fit `StandardScaler` on **`X_train` only** (`fit_transform(X_train)`), then apply that exact scaler to `X_test` (`transform(X_test)`)—preventing test-set statistics from leaking into training.
4. Train `GaussianNB`, `KNeighborsClassifier(n_neighbors=5)`, and `MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True)`.
5. Measure **Accuracy, Precision, Recall, F1** (for `is_phishing == 1`), **Confusion Matrix**, and `train_time_s` / `predict_time_s`.

### Line-by-Line Explanation (`src/models.py`)

* **`load_sample(self, features_path=...)`**
  * Reads `data/features.csv`, selects the 14 columns in `self.feature_names` as `X` and `is_phishing` as `y`.
  * Uses `train_test_split(..., train_size=50000, stratify=y, random_state=42)` so the 50k sample preserves the exact ~57.2% / ~42.8% class balance.
* **`split_and_scale(self, X, y, random_state=42)`**
  * Splits `X, y` into 80% train and 20% test (`test_size=0.2, stratify=y`).
  * `scaler = StandardScaler()` standardizes every feature to mean `0` and std `1` (`(x - mean) / std`) so large-range features (`url_length`) do not overpower binary `0/1` features (`has_at`) in kNN distances or MLP gradients.
  * `scaler.fit_transform(X_train)` computes mean/std from training rows only; `scaler.transform(X_test)` reuses those training stats on test rows (no leakage).
* **`build_models(self, random_state=42)`**
  * Creates fresh untrained instances of `GaussianNB()`, `KNeighborsClassifier(n_neighbors=5)`, and `MLPClassifier(...)`.
* **`train_and_evaluate_once(self, X, y, random_state=42)`**
  * Loops over the 3 models, times `.fit(...)` and `.predict(...)` with `time.perf_counter()`, and computes `accuracy_score`, `precision_score`, `recall_score`, `f1_score` (`pos_label=1`), and `confusion_matrix`.

### Key Concepts (Viva Prep)
* **Why a test set exists:** Accuracy on training data only measures memorization; a held-out test set measures generalization to unseen URLs.
* **Confusion matrix `[[TN, FP], [FN, TP]]`:**
  * **TN (True Negative):** Legitimate URL correctly marked `Looks safe`.
  * **FP (False Positive):** Legitimate URL wrongly flagged `Phishing` (annoying false alarm).
  * **FN (False Negative):** Phishing URL wrongly marked `Looks safe` (**the dangerous mistake**, because a user might click a real phishing link!).
  * **TP (True Positive):** Phishing URL correctly caught as `Phishing`.
* **Why Recall on the phishing class (`TP / (TP + FN)`) matters most:** High recall means fewer false negatives (fewer missed phishing links).

### What We Observed (Phase 4 Single-Run Results, `random_state=42`)
* **Metrics table (on 10,000 test URLs: `5,719` legit + `4,281` phishing):**
  * **Naive Bayes:** Accuracy `0.9913` | Precision `0.9962` | Recall `0.9834` | F1 `0.9898` | Train `0.021s` | Predict `0.002s` | CM `[[5703, 16], [71, 4210]]`
  * **kNN:** Accuracy `0.9979` | Precision `0.9993` | Recall `0.9958` | F1 `0.9975` | Train `0.087s` | Predict **`6.377s`** | CM `[[5716, 3], [18, 4263]]`
  * **MLP:** Accuracy **`0.9982`** | Precision `0.9991` | Recall **`0.9967`** | F1 **`0.9979`** | Train `3.685s` | Predict **`0.006s`** | CM `[[5715, 4], [14, 4267]]`
* **`predict_proba` test on `http://paypal.secure-login.xyz/verify`:** All three models output `phishing_prob = 1.0000`.
* **Key observation:** **MLP** achieved the highest Recall (`0.9967`, only `14` missed phishing URLs) and highest F1 (`0.9979`) while predicting in `0.006s` (~1,000× faster at prediction time than kNN's `6.377s`!).

### Phase 4 Checkpoint: Passed
* All 3 models trained, scaled cleanly without leakage, and compared across 4 metrics + confusion matrices + timing.

---

## Phase 5: Proper Evaluation (`src/evaluate.py`, `src/plots.py`, & `models/`)

**Goal:** Repeat training/testing across 5 random seeds (`0..4`), compute `mean ± std`, generate report charts, analyze feature importance, pick the best model, and persist all artifacts with `joblib`.

### Workflow
1. Create `Evaluator` in `src/evaluate.py` using `ModelTrainer`.
2. Loop over 5 seeds (`0, 1, 2, 3, 4`): each seed creates a fresh stratified 80/20 split, fits a fresh `StandardScaler` on train only, and trains/evaluates all 3 models.
3. Compute sample mean (`np.mean`) and sample std (`np.std(..., ddof=1)`) across the 5 runs and save CSV tables in `plots/`.
4. Select the best model by highest mean Recall (breaking ties with F1) and run `permutation_importance` on the test split.
5. Generate 3 report-ready Matplotlib charts in `plots/` (`phase5_model_comparison.png`, `phase5_confusion_matrices.png`, `phase5_feature_importance.png`).
6. Save `scaler.joblib`, `naive_bayes.joblib`, `knn.joblib`, `mlp.joblib`, `feature_names.joblib`, `best_model_name.joblib`, and `class_feature_means.joblib` into `models/`, and verify reloading produces identical predictions.

### Line-by-Line Explanation (`src/evaluate.py` & `src/plots.py`)

* **`Evaluator.run_five_seeds(self, X, y)`**
  * Loops `for seed in self.seeds:` calling `self.trainer.train_and_evaluate_once(X, y, random_state=seed)` so each run tests a different random 80/20 split and MLP weight initialization.
  * Collects all 15 run rows (`3 models × 5 seeds`) into `per_run_df` (`plots/phase5_per_run_results.csv`).
  * Aggregates per model using `np.mean(sub[m])` and `np.std(sub[m], ddof=1)` (`ddof=1` gives sample standard deviation across the 5 runs).
* **`Evaluator.compute_feature_importance(self, model, X_test_s, y_test)`**
  * Calls `sklearn.inspection.permutation_importance(..., scoring="f1", n_repeats=5, random_state=42)`.
  * How permutation importance works: it shuffles one feature column at a time on the test set and measures how much the F1 score drops. Larger F1 drop = more important feature.
* **`Evaluator.save_artifacts(...)`**
  * Computes `class_means_df = full_df.groupby("is_phishing")[feature_names].mean()` so the web app can plot class averages without loading the 54 MB CSV.
  * Uses `joblib.dump(...)` to serialize the scaler, all 3 models, feature order, best model name, and class means into `models/`.
* **Reload Verification:**
  * Loads `scaler.joblib` and `mlp.joblib` back from disk and runs `assert np.allclose(orig_preds, reload_preds)` to guarantee saved models produce exact identical probabilities.
* **Plotting Helpers in `src/plots.py`:**
  * `plot_model_comparison`: Grouped bar chart with `yerr=stds` error bars and bar-top labels.
  * `plot_confusion_matrices`: 1×3 side-by-side heatmaps (`imshow`) with `TN, FP, FN, TP` counts annotated inside each cell.
  * `plot_feature_importance`: Horizontal bar chart (`barh`) sorted from most to least important feature.
  * `plot_url_vs_class_averages`: Grouped bar chart comparing the pasted URL's features (`url_length`, `dot_count`, `domain_hyphens`, `digit_count`, `subdomain_count`, `path_length`, `special_char_count`) against the average legitimate and average phishing URL.

### What We Observed (Phase 5 Run, Seeds 0..4)
* **5-Run Table (`mean ± std`):**
  * **Naive Bayes:** Accuracy `0.9919 ± 0.0011` | Precision `0.9955 ± 0.0010` | Recall `0.9856 ± 0.0018` | F1 `0.9905 ± 0.0013` | Train `0.030 ± 0.007s` | Predict `0.0035 ± 0.0014s`
  * **kNN:** Accuracy `0.9974 ± 0.0004` | Precision `0.9992 ± 0.0004` | Recall `0.9946 ± 0.0007` | F1 `0.9969 ± 0.0004` | Train `0.147 ± 0.047s` | Predict **`9.5403 ± 3.1328s`**
  * **MLP:** Accuracy **`0.9977 ± 0.0002`** | Precision **`0.9995 ± 0.0002`** | Recall **`0.9952 ± 0.0007`** | F1 **`0.9974 ± 0.0003`** | Train `6.149 ± 2.114s` | Predict **`0.0094 ± 0.0024s`**
* **Why MLP was chosen as best model:** Highest Recall (`0.9952`), highest F1 (`0.9974`), lowest variance across splits (`±0.0002` accuracy), ~1,000× faster prediction than kNN (`0.0094s` vs `9.5403s`), and tiny saved model size (`81 KB` vs kNN's `9.7 MB`, because kNN stores all 40,000 training samples inside the `.joblib` file!).
* **Top Permutation Feature Importances (MLP, F1 drop):**
  1. `uses_https`: `0.2832`
  2. `subdomain_count`: `0.1725`
  3. `dot_count`: `0.1311`
  4. `special_char_count`: `0.1216`
  5. `path_length`: `0.0640`
  6. `digit_count`: `0.0481`
  7. `url_length`: `0.0294`
  *(Note how `uses_https` and `path_length` rank high—confirming our Phase 3 finding about PhiUSIIL's dataset distribution!)*

### Phase 5 Checkpoint: Passed
* `plots/phase5_results.csv`, 3 evaluation chart images, and all 7 `.joblib` files in `models/` exist and pass reload verification.

---

## Phase 6: The Streamlit Web App (`app.py`)

**Goal:** Build a single-page interactive Streamlit web app that accepts a pasted URL, handles bad input gracefully, displays the verdict + probability, lists plain-language warning signs, renders the Matplotlib comparison chart, and compares all 3 models side by side.

### Workflow
1. Cache model loading with `@st.cache_resource` so `models/*.joblib` are loaded once instead of on every Streamlit rerun.
2. Validate user input (`validate_url`) before extracting features so empty inputs, spaces, or missing schemes return friendly warnings instead of crashes.
3. Add two demo buttons (`Try Safe Example` and `Try Phishing Example`) wired via `st.session_state` so demos run smoothly in one click.
4. Pass the cleaned URL through the **exact same** `URLFeatureExtractor`, `feature_names` column order, and saved `StandardScaler` used during training.
5. Display the primary verdict (`MLP`), plain-language warnings (`extractor.explain()`), 14-feature table, Matplotlib chart (`st.pyplot`), and 3-model side-by-side comparison (`st.columns(3)`).

### Line-by-Line Explanation (`app.py`)

* **`@st.cache_resource` on `load_artifacts(models_dir=Path("models"))`**
  * Streamlit re-executes the entire script from top to bottom on every button click or text change. `@st.cache_resource` keeps the loaded scaler, 3 models, feature order, and class means in memory across reruns so predictions stay instant.
* **`validate_url(raw_url)`**
  * Strips whitespace (`(raw_url or "").strip()`).
  * Rejects empty strings, any internal whitespace (`any(ch.isspace() ...)`), missing `http://` or `https://`, or missing/invalid hostnames (`"." not in host`), returning `(clean_url, error_message)`.
* **`st.session_state["url_input"]` and `st.session_state["run_check"]`**
  * Stores the active URL text and whether a check has been triggered across Streamlit reruns, allowing the two example buttons (`Try Safe Example` / `Try Phishing Example`) to populate the input box and immediately display results.
* **Prediction pipeline inside `main()`:**
  * `features = extractor.extract(clean_url)` extracts the 14 numbers.
  * `row_df = pd.DataFrame([features], columns=feature_names)` locks in the exact training column order.
  * `row_scaled = scaler.transform(row_df)` applies the **training** scaler (never `fit_transform` on live input!).
  * Loops over `Naive Bayes`, `kNN`, and `MLP` calling `.predict(row_scaled)` and `.predict_proba(row_scaled)[0][1]`.
* **UI Outputs:**
  * `st.error` / `st.success` for the primary verdict + `st.caption` disclaimer that URL-text analysis does not guarantee website safety.
  * `st.markdown` bullet list for `extractor.explain(clean_url)` + `st.dataframe(..., width="stretch")` for the 14 extracted features.
  * `st.pyplot(fig)` + `plt.close(fig)` for `plot_url_vs_class_averages(features, class_means)`.
  * `st.columns(len(models))` + `st.metric(...)` for the 3-model side-by-side comparison.

### What We Tested (`streamlit.testing.v1.AppTest`)
* **Safe example (`https://www.google.com`):**
  * Verdict: `Looks safe — 99.8% confidence safe (0.2% phishing probability; primary model: MLP)`
  * Side-by-side: Naive Bayes `0.0%`, kNN `0.0%`, MLP `0.2%`.
* **Phishing example (`http://secure-login.paypal.verify-account.xyz/update?id=48291`):**
  * Verdict: `Phishing — 100.0% phishing probability (primary model: MLP)`
  * Side-by-side: Naive Bayes `100.0%`, kNN `100.0%`, MLP `100.0%`.
* **Bad inputs tested (zero crashes):**
  * `""` → `"Please paste a URL before clicking Check."`
  * `"https://bad url.com"` → `"URLs cannot contain spaces. Please remove spaces and try again."`
  * `"google.com/login"` → `"Please include http:// or https:// at the start of the URL (for example: https://www.google.com)."`
* **Interesting model nuance observed earlier:** On `https://www.southbankmosaics.com`, MLP (`1.0%`) and kNN (`0.0%`) said `Looks safe`, while Naive Bayes predicted `100.0%` phishing because its feature-independence and Gaussian variance assumptions amplify small deviations on zero-variance features.

### Phase 6 Checkpoint: Passed
* `app.py` runs cleanly end-to-end from saved `models/` artifacts with zero deprecation warnings or exceptions.

---

## Phase 7 & Bias Fix: Experiment A vs. Experiment B (Steps 1–5)

**Problem discovered during app review:** Typing `https://example.com`, `https://hec.gov.pk`, or `https://www.dawn.com/news` into the Phase 6 app triggered **Phishing** verdicts (`~97.5%–99.8%` on MLP/kNN), even though those are clearly legitimate domains.

### Step 1: Reproducing the Collection Bias (`src/bias_check.py`)
* **Workflow:** Measured the per-class percentage of URLs having `www.`, a path, `https://`, and a non-`www` subdomain, plus per-class `mean / min / max` across all 14 Experiment A features.
* **Exact numbers (`results/bias_shares.csv` & `results/bias_collection_chart.png`):**
  * **Legitimate (`134,850` URLs):** `has_www = 100.00%`, `has_path = 0.00%`, `uses_https = 100.00%`, `has_non_www_subdomain = 14.82%`.
  * **Phishing (`100,945` URLs):** `has_www = 41.35%`, `has_path = 59.86%`, `uses_https = 48.74%`, `has_non_www_subdomain = 56.74%`.
  * **Why `https://example.com` failed in Experiment A:** Every legitimate URL in PhiUSIIL had `dot_count >= 2` (`min = 2.0`), `special_char_count >= 5` (`min = 5.0`), and `path_length == 0` (`max = 0.0`). Any legitimate URL omitting `www.` (`dot_count = 1`) or including a normal path looked "unprecedentedly phishing" to the models.

### Step 2: Freezing Experiment A (`src/freeze_exp_a.py`)
* Copied the original 14-feature pipeline (`models/exp_a/*.joblib`) and 5-run results (`results/exp_a_*`) using `shutil.copy2` without modifying or deleting the originals, preserving an untouched baseline (`99.77%` MLP accuracy on PhiUSIIL).

### Step 3: Building Experiment B — Debiased Host-Only (`src/features.py`, `src/data.py`, `src/train_exp_b.py`)
* **3a–3c (`URLFeatureExtractor.normalize_host` & `extract_host_features`):**
  * `normalize_host(url)` cleans/lowercases input, prepends `http://` if missing, extracts `.hostname` via `urlparse` (dropping scheme, port, `user@`, path, query, fragment; catching `ValueError`), and removes leading `"www."` with `.removeprefix("www.")` (not `.lstrip("www.")`, which would damage `wikipedia.org`).
  * `extract_host_features(url)` computes **9 host-only features** (`host_length`, `dot_count`, `hyphen_count`, `digit_count`, `digit_ratio`, `special_char_count`, `has_ip`, `has_punycode`, `tld_length`). Raw-URL traits (`uses_https`, `path_length`, `query_param_chars`, `subdomain_count`, `suspicious_keyword_count`, `has_at`, `is_shortener`) stay in `explain(url)` warnings only.
* **3d (`deduplicate_by_host` in `src/data.py` → `data/features_exp_b.csv`):**
  * **Before dedupe:** `235,795` rows (`134,850` legitimate, `100,945` phishing).
  * **Dropped conflicting hosts (appearing as both `0` and `1`):** `58` hosts (`159` rows).
  * **Removed duplicate-host rows:** `16,600` rows (mostly phishing URLs sharing the same domain across different paths), preventing the same domain from appearing in both train and test.
  * **After dedupe:** `219,036` rows (`134,792` legitimate, `84,244` phishing).
* **3f (Single-feature leakage check via depth-1 `DecisionTreeClassifier` in `results/exp_b_leakage_check.csv`):**
  * `0` features flagged (`>= 0.90` threshold). Highest single-feature accuracy was `dot_count` (`0.7488`, F1 `0.6415`), followed by `digit_ratio` / `digit_count` (`0.7436`), `host_length` (`0.7370`), `special_char_count` (`0.7358`).
* **3e (5-seed training on 50k stratified sample, `models/exp_b/`):**
  * **Naive Bayes:** Accuracy `0.7466 ± 0.0026`, Precision `0.9388 ± 0.0042`, Recall `0.3650 ± 0.0068`, F1 `0.5256 ± 0.0072`
  * **kNN:** Accuracy `0.7963 ± 0.0103`, Precision `0.7967 ± 0.0364`, Recall `0.6342 ± 0.0182`, F1 `0.7055 ± 0.0083` (`Predict 3.0772s`, `9.7 MB`)
  * **MLP (Primary):** Accuracy `0.8214 ± 0.0026`, Precision `0.9061 ± 0.0117`, Recall `0.5980 ± 0.0162`, F1 `0.7203 ± 0.0082` (`Predict 0.0062s`, `81 KB`) — chosen as primary over kNN because it leads on F1, Accuracy, Precision, ~500× faster live prediction, and 120× smaller file size while staying within 3.6% of kNN's recall.
  * **Key observation:** Stripping PhiUSIIL's `www.`/`https://`/`path` shortcuts dropped PhiUSIIL accuracy from `99.8%` to `75–82%`, proving most of A's score came from collection artifacts.

### Steps 4 & 5: Held-Out Realistic Test Set & A vs. B Comparison (`data/realistic_test_urls.csv`, `src/compare_experiments.py`)
* **Dataset (`45` URLs, plain text only, never fetched):** `25` diverse legitimate URLs (with/without `www.`, paths, queries, subdomains, `http://` & `https://`, and Pakistani sites like `hec.gov.pk`, `nadra.gov.pk`, `www.dawn.com/news`, `lums.edu.pk/admissions`) + `20` real phishing-feed URLs (`brt-rz*.eu.cc`, `allegrolokalnie.*.lat/.cfd`, `pitsm.eu.cc`, `monespacevideos.com`).
* **Realistic Set Results (`results/comparison_realistic.csv` & `results/comparison_realistic_confusion_matrices.png`):**
  * **Exp A — Naive Bayes:** Acc `0.6889`, Prec `0.5882`, Rec `1.0000`, F1 `0.7407` (`11 TN, 14 FP, 0 FN, 20 TP`).
  * **Exp A — kNN & MLP:** Acc `0.5333`, Prec `0.4878`, Rec `1.0000`, F1 `0.6557` (`4 TN, 21 FP, 0 FN, 20 TP`) — falsely flagged `21/25` real legitimate URLs (`google.com`, `github.com`, `hec.gov.pk`, `www.dawn.com/news`, etc.)!
  * **Exp B — Naive Bayes:** Acc `0.6222`, Prec `1.0000`, Rec `0.1500`, F1 `0.2609` (`25 TN, 0 FP, 17 FN, 3 TP`) — **0 false positives** on legitimate sites!
  * **Exp B — kNN & MLP:** Acc `0.5111`, Prec `0.3750`, Rec `0.1500`, F1 `0.2143` (`20 TN, 5 FP, 17 FN, 3 TP`) — fixed `google.com`, `github.com`, `hec.gov.pk`, `www.dawn.com/news`, etc. (the 5 remaining FPs were subdomain hosts like `mail.google.com` and `scholar.google.com`).
* **Honest limitation discovered (`results/comparison_realistic_misclassified.csv`):** Experiment B caught the 3 `allegrolokalnie.*.lat/.cfd` domains with long digits/subdomains, but missed the 17 short/word-like phishing domains (`brt-rz*.eu.cc`, `pitsm.eu.cc`, `monespacevideos.com`) because clean-looking typosquatting domains cannot be separated by domain-text statistics alone without domain age (WHOIS), blocklists, or page inspection.

### Steps 6 & 7: Experiment B Web App (`app.py`, `src/plots.py`) & Housekeeping (`README.md`, `requirements.txt`, `tests_quick.py`)
* **Updated `app.py` & `src/plots.py`:**
  * Loaded `models/exp_b/` artifacts (`kNN` primary model, `feature_names`, `scaler`, `class_feature_means`) and used `extractor.normalize_host` + `extractor.extract_host_features`.
  * Removed all `example.com` placeholders; added **Try Safe URL (with path)** (`https://www.dawn.com/news`) and **Try Phishing Example** (`http://secure-login.paypal.verify-account.xyz/update?id=48291`).
  * Separated the **ML Domain Verdict** (with note that ML checks normalized domain only) from the **Warning Signs** panel (`extractor.explain` checks raw URL for HTTPS, path length, `@`, keywords, subdomains, shorteners).
  * Added `plot_host_vs_class_averages()` in `src/plots.py` for the Experiment B Matplotlib chart.
* **Housekeeping:**
  * Wrote student-friendly [README.md](README.md) with dataset link, bias/experiment comparison tables, setup, and exact run commands.
  * Generated `requirements.txt` (`45` pinned packages via `pip freeze`).
  * Added `tests_quick.py` covering `normalize_host`, empty/malformed inputs, `validate_url`, and Experiment B relative-path model loading.
