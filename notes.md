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
