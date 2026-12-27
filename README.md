# Fake Social Media Profile Detection

[![CI](https://github.com/AbhishekPatel9305/Fake-Profile-Detection-Using-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/AbhishekPatel9305/Fake-Profile-Detection-Using-ML/actions/workflows/ci.yml)
[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://fake-profile-detection-using-m-krudhceug2t9vqbvb9uebu.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Chrome Extension](https://img.shields.io/badge/Chrome%20Extension-Manifest%20V3-4285F4?logo=googlechrome&logoColor=white)](extension/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-16A34A)](LICENSE)

A production-structured machine learning project for estimating whether a social media account behaves like a **genuine** or **fake** profile — built around **language-agnostic behavioral signals**, a **live Streamlit web app**, and a **100% offline Manifest V3 Chrome Extension**.

**[Launch Live Web App →](https://fake-profile-detection-using-m-krudhceug2t9vqbvb9uebu.streamlit.app/)**

---

## Core capabilities

- **Paste a profile link (official public APIs only):** Live fetching and instant scoring with zero scraping, zero login-wall bypasses, and SSRF host validation.
- **1-click Chrome Extension (Manifest V3):** Reads visible counts directly from open Instagram, X (Twitter), Bluesky, Mastodon, and TikTok tabs and runs the **exact exported 250-tree Random Forest (`extension/model.json`, 177 KB) offline** inside the browser — zero typing, zero server, zero data leaving your device. See [extension/README.md](extension/README.md).
- **Dual-model design:**
  - **Full 10-feature model** (`best_model.joblib`) for X/Twitter-style data with likes-given and listed counts.
  - **Universal 6-feature model** (`public_api_model.joblib`) using only posts, followers, following, and 3 ratios — prevents unfair `likes = 0` penalties on APIs and headers that omit likes-given.
- **Counterfactual explanations:** Replaces one raw feature at a time with the genuine training median and reports the exact change in `P(Fake)` (percentage points).
- **Bulk CSV moderation scanner:** Upload a CSV, preview risk-tier distribution, filter accounts (`High` / `Moderate` / `Low`), and download scored reports.

## Live link support matrix

| Platform | Live Link Mode | Notes |
| --- | --- | --- |
| **Bluesky** (`bsky.app/profile/...`) | Free official API | Auto-fetches avatar, bio, age, counts + instant ML score |
| **Mastodon / Fediverse** (`@user@instance`) | Free official API | SSRF-guarded lookup, bot badge + instant ML score |
| **GitHub** (`github.com/...`) | Free official API | Developer account trust checks (non-Twitter platform) |
| **X / Twitter** (`x.com/...`) | Optional API v2 token | Supports `X_BEARER_TOKEN` in `st.secrets` or UI; Chrome Extension works with zero key |
| **Instagram · TikTok · LinkedIn · Facebook** | Extension / 5s check | Walled platforms block unauthenticated fetches; use the **Chrome Extension** for 1-click checks or the built-in 3-count scorer |

## Quick start

### 1. Run the web app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Install the Chrome Extension (30 seconds)

1. Open `chrome://extensions` (or `edge://extensions`) and enable **Developer mode**.
2. Click **Load unpacked** and select the [`extension/`](extension/) directory.
3. Open any supported profile page and click the **Fake Profile Detector** shield icon.

### 3. Retrain models & regenerate artifacts

```bash
python -m src.train                    # Trains both models, runs bias audit, saves plots & JSON
python -m src.export_extension_model   # Re-exports extension/model.json from public_api_model.joblib
pytest -v                              # Runs all 14 unit, fetcher & Streamlit AppTest checks
```

## Key engineering fixes & bias audit

1. **Eliminated language shortcut bias:** Auditing `users.csv` (`E13`, genuine) and `fusers.csv` (`INT`, fake) showed that **87.6%** of genuine accounts are Italian (`it`) while **99.9%** of fake accounts are English (`en`). A legacy Random Forest assigned **29.1%** of its importance to `lang_code` alone. Removing `lang_code` yields a portable, behavior-driven model with **98.28%** balanced accuracy on the English-only test slice.
2. **Fixed label-alignment bug:** The earlier notebook concatenated `[genuine, fake]` while constructing labels as `[0]*len(fake) + [1]*len(genuine)`, mislabeling 144 genuine profiles and reporting ~94.3% accuracy. Labels are now explicitly aligned (`1 = Genuine, 0 = Fake`).
3. **Zero preprocessing leakage:** Feature engineering lives in one shared module (`src/features.py`), linear transforms (`log1p` + `StandardScaler`) stay inside scikit-learn `Pipeline` objects, and reference medians are computed strictly on the training split.
4. **Offline JS parity:** The Chrome extension's pure-JavaScript Random Forest matches `scikit-learn` predictions with `max_diff = 0.000000`.

## Features (language-agnostic)

**Full model (10 features):**
- Raw counts: `statuses_count`, `followers_count`, `friends_count`, `favourites_count`, `listed_count`
- Engineered ratios: `followers_to_friends_ratio`, `favourites_to_statuses_ratio`, `statuses_per_follower`, `listed_to_followers_ratio`, `network_balance`

**Universal Public-API / Extension model (6 features):**
- Raw counts: `statuses_count`, `followers_count`, `friends_count`
- Engineered ratios: `followers_to_friends_ratio`, `statuses_per_follower`, `network_balance`

*(Optional `account_age_days` is used strictly for advisory posts/day context in the UI to avoid snapshot-year drift.)*

## Model benchmark

Dataset: **2,818 profiles** (`1,481` genuine `E13`, `1,337` fake `INT`; 80:20 stratified split = `2,254` train / `564` test; 5-fold stratified CV).

| Model | CV Accuracy | CV Macro F1 | CV ROC-AUC | Test Accuracy | Test ROC-AUC | Brier Score | EN-only Bal. Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(selected)* | **0.9947** | **0.9947** | **0.9999** | 0.9911 | **0.9999** | **0.00371** | 0.9828 |
| HistGradientBoosting | 0.9947 | 0.9947 | 0.9996 | 0.9947 | 0.9998 | 0.00557 | 0.9865 |
| Extra Trees | 0.9933 | 0.9933 | 0.9998 | 0.9929 | 0.9999 | 0.00881 | 0.9846 |
| Gradient Boosting | 0.9933 | 0.9933 | 0.9989 | 0.9947 | 0.9999 | 0.00514 | 0.9846 |
| Logistic Regression | 0.9862 | 0.9862 | 0.9968 | 0.9858 | 0.9995 | 0.01111 | 0.9846 |
| *Universal 3-count RF (`public_api_model`)* | *0.9933* | *0.9933* | *0.9997* | *0.9911* | *0.9979* | *0.00714* | *0.9828* |

Held-out test confusion matrix (`Random Forest`, `n = 564`): `266 TN`, `2 FP`, `3 FN`, `293 TP` (Fake recall `99.3%`, Genuine recall `99.0%`).

## Evaluation plots

![Model comparison](results/model_comparison.png)
![Confusion matrix](results/confusion_matrix.png)
![ROC curves](results/roc_curve.png)
![Learning curve](results/learning_curve.png)
![Permutation feature importance](results/feature_importance.png)

## Repository structure

```text
Fake-Profile-Detection-Using-ML/
├── app.py                         # Streamlit web application (4 views)
├── .streamlit/config.toml         # Dual light/dark theme configuration
├── data/
│   ├── users.csv                  # Genuine profiles (MIB Twitter E13)
│   └── fusers.csv                 # Fake profiles (MIB Twitter INT)
├── extension/                     # Manifest V3 Chrome Extension (offline 250-tree RF)
│   ├── manifest.json              # Minimal permissions (activeTab, scripting)
│   ├── model.json                 # Exact exported Random Forest (~177 KB)
│   ├── content.js                 # Read-only DOM stat reader
│   ├── predictor.js               # Pure JS inference & counterfactuals
│   ├── popup.html / .css / .js
│   ├── icons/                     # 16, 48, 128 px shield icons
│   └── README.md
├── models/
│   ├── best_model.joblib          # Full 10-feature pipeline
│   ├── public_api_model.joblib    # Universal 6-feature pipeline
│   └── model_metadata.json        # Metrics, ROC curves, medians & bias audit
├── results/                       # Evaluation charts generated by src/train.py
├── src/
│   ├── __init__.py
│   ├── features.py                # Shared validation & feature engineering
│   ├── fetcher.py                 # Official-API parser, SSRF guard & live fetcher
│   ├── predict.py                 # Reusable single/batch inference & explanations
│   ├── train.py                   # Reproducible training & bias audit pipeline
│   └── export_extension_model.py  # Exports sklearn RF to extension/model.json
├── tests/
│   └── test_pipeline.py           # 14 automated unit, fetcher & UI tests
├── .gitignore
├── LICENSE                        # MIT License
└── requirements.txt
```

## Limitations & responsible use

- The training corpus (`users.csv` / `fusers.csv`) comes from the classic MIB Twitter dataset (February 2015 snapshot). High benchmark scores (~99.5%) reflect how distinct 2015-era `INT` bots are from `E13` human accounts.
- Modern coordinated bots imitate human activity ratios more closely. Treat scores as a **probabilistic risk triage signal**, not definitive proof.

## License

MIT License — see [LICENSE](LICENSE).
