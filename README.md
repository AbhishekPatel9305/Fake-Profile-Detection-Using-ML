# Fake Social Media Profile Detection

A clean, production-structured machine learning project and interactive **Streamlit** web application for estimating whether a social media account behaves like a genuine or fake profile — using **language-agnostic behavioral metrics**, a leak-free scikit-learn pipeline, counterfactual explanations, bulk CSV scanning, and a documented dataset bias audit.

## What makes this real-world usable

- **Paste a profile link (live official APIs):** Paste a public link or handle to analyze it directly:
  - **Bluesky** (`bsky.app/profile/...`) — free live public API fetch + ML risk score
  - **Mastodon / Fediverse** (`mastodon.social/@...`, `@user@instance`) — free live public API fetch + ML risk score (with SSRF host guard)
  - **GitHub** (`github.com/...`) — free live public API fetch + developer trust checks
  - **X / Twitter** (`x.com/...`) — optional official API v2 Bearer Token (`X_BEARER_TOKEN` in `st.secrets` or UI), or instant 5-second manual fallback
  - **Instagram / TikTok / LinkedIn / Facebook** — transparent API/login-wall notice (zero illegal scraping or CAPTCHA bypass) + clickable link + instant 3-count quick check
- **Check manually (two models):** Choose **Full 5-count** (X/Twitter-style counts) or **Quick 3-count** (posts, followers, following only — prevents unfair `likes = 0` penalties on platforms that omit likes-given). Includes risk gauge, counterfactual explanations (`Δ P(Fake)` in percentage points vs genuine median), derived ratios, and advisory context notes.
- **Chrome Extension (1-click on Instagram / X / TikTok / Bluesky / Mastodon):** Load the `extension/` folder (Manifest V3) to read visible profile stats directly from any open browser tab and run the **exact exported 250-tree Random Forest (`extension/model.json`, ~177 KB) 100% offline** — zero typing, zero paid APIs, zero server, zero data leaving your browser. See [extension/README.md](extension/README.md).
- **Bulk CSV scan:** Upload any CSV with the 5 required columns, preview risk distribution, filter by tier, and download the scored report (`fake_profile_scan_results.csv`). Includes a one-click sample CSV template and demo batch.
- **Model insights & fairness audit:** Interactive comparison of 5 ML pipelines, permutation feature importance, confusion matrix, learning curve, and a quantitative audit explaining why the `lang` column was removed.

## Quick start

```bash
pip install -r requirements.txt

# 1. Run the interactive web app
streamlit run app.py

# 2. (Optional) Re-train all models & regenerate plots/metadata
python -m src.train

# 3. Run the automated test suite
pytest -v
```

## Key engineering fixes & insights

1. **Removed language shortcut bias:** An audit of the raw dataset (`users.csv` / `E13` genuine vs `fusers.csv` / `INT` fake) revealed that **87.6%** of genuine accounts are Italian (`it`), while **99.9%** of fake accounts are English (`en`). Keeping `lang_code` caused a legacy Random Forest to assign **29.1%** of its total feature importance to language alone. Dropping `lang_code` produces a portable, language-agnostic model with comparable accuracy and strong English-only performance.
2. **Fixed label-alignment bug from legacy notebook:** The earlier Colab export concatenated `[genuine, fake]` but constructed labels as `[0]*len(fake) + [1]*len(genuine)`, mislabeling 144 genuine profiles and artificially reporting ~94.3% accuracy. Aligning labels explicitly (`1 = Genuine, 0 = Fake`) fixed the evaluation pipeline.
3. **Zero preprocessing leakage:** Feature engineering lives in a single shared module (`src/features.py`), linear transforms (`log1p` + `StandardScaler`) live inside scikit-learn `Pipeline` objects, and reference medians are computed strictly from the training split.
4. **Counterfactual risk explanations:** Instead of black-box labels or hardcoded rules, each profile check replaces one raw feature at a time with the genuine training median, re-computes derived ratios, and reports the exact change in `P(Fake)` in percentage points.

## Features used (10 language-agnostic signals)

**Raw public inputs (5):**
- `statuses_count` — total posts / tweets
- `followers_count` — followers
- `friends_count` — following
- `favourites_count` — likes / favourites given
- `listed_count` — times added to public lists (defaults to `0` on platforms without lists)

**Engineered behavioral ratios (5):**
- `followers_to_friends_ratio` = `followers / (friends + 1)`
- `favourites_to_statuses_ratio` = `favourites / (statuses + 1)`
- `statuses_per_follower` = `statuses / (followers + 1)`
- `listed_to_followers_ratio` = `listed / (followers + 1)`
- `network_balance` = `(followers - friends) / (followers + friends + 1)` ∈ `[-1, 1]`

*(Optional `account_age_days` is used strictly for advisory posts/day context in the UI, keeping the ML model free from snapshot-year drift.)*

## Model benchmark (5-fold stratified CV + held-out test set)

Dataset: **2,818 profiles** (`1,481` genuine `E13`, `1,337` fake `INT`; 80:20 stratified split = `2,254` train / `564` test).

| Model | CV Accuracy | CV Macro F1 | CV ROC-AUC | Test Accuracy | Test ROC-AUC | Brier Score | EN-only Bal. Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(selected)* | **0.9947** | **0.9947** | **0.9999** | 0.9911 | **0.9999** | **0.00371** | 0.9828 |
| HistGradientBoosting | 0.9947 | 0.9947 | 0.9996 | 0.9947 | 0.9998 | 0.00557 | 0.9865 |
| Extra Trees | 0.9933 | 0.9933 | 0.9998 | 0.9929 | 0.9999 | 0.00881 | 0.9846 |
| Gradient Boosting | 0.9933 | 0.9933 | 0.9989 | 0.9947 | 0.9999 | 0.00514 | 0.9846 |
| Logistic Regression | 0.9862 | 0.9862 | 0.9968 | 0.9858 | 0.9995 | 0.01111 | 0.9846 |
| *Universal 3-count RF (`public_api_model.joblib`)* | *0.9933* | *0.9933* | *0.9997* | *0.9911* | *0.9979* | *0.00714* | *0.9828* |

Held-out test confusion matrix (`Random Forest`, `n = 564`): `266 TN`, `2 FP`, `3 FN`, `293 TP` (Fake recall `99.3%`, Genuine recall `99.0%`).

## Evaluation plots

Generated automatically by `python -m src.train`:

![Model comparison](results/model_comparison.png)
![Confusion matrix](results/confusion_matrix.png)
![ROC curves](results/roc_curve.png)
![Learning curve](results/learning_curve.png)
![Permutation feature importance](results/feature_importance.png)

## Project structure

```text
Fake-Profile-Detection-Using-ML/
├── app.py                     # Streamlit web application (single check, bulk CSV, insights)
├── .streamlit/config.toml     # Dual light/dark theme configuration
├── data/
│   ├── users.csv              # Genuine profiles (MIB Twitter E13)
│   └── fusers.csv             # Fake profiles (MIB Twitter INT)
├── extension/                 # Manifest V3 Chrome Extension (offline JS Random Forest)
│   ├── manifest.json          # Minimal permissions (activeTab, scripting)
│   ├── model.json             # Exact exported 250-tree model (~177 KB)
│   ├── content.js             # Read-only DOM stat reader (IG, X, Bluesky, Mastodon, TikTok)
│   ├── predictor.js           # Pure JS Random Forest + counterfactual explanations
│   ├── popup.html / .css / .js
│   └── icons/                 # 16, 48, 128 px shield icons
├── models/
│   ├── best_model.joblib      # Full 10-feature pipeline
│   ├── public_api_model.joblib # Universal 6-feature pipeline (3 public counts)
│   └── model_metadata.json    # Benchmark metrics, ROC curves, stats & bias audit
├── notebooks/
│   └── exploration.ipynb      # Original exploration notebook
├── results/                   # Generated evaluation charts
├── src/
│   ├── features.py            # Shared loading, validation & feature engineering
│   ├── fetcher.py             # Official-API URL parser, SSRF guard & live fetcher
│   ├── train.py               # Reproducible training, benchmarking & bias audit
│   └── predict.py             # Reusable single/batch inference & explanations
├── tests/
│   └── test_pipeline.py       # pytest suite + headless Streamlit AppTest
├── LICENSE                    # MIT License
└── requirements.txt
```

## Limitations & responsible use

- The benchmark dataset (`users.csv` / `fusers.csv`) comes from the classic MIB Twitter corpus (February 2015 snapshot). High offline scores (~99.5%) reflect how distinct 2015-era `INT` bots are from `E13` human accounts.
- Modern coordinated bots imitate human activity ratios more closely. Treat the model output as a **probabilistic risk triage signal**, not proof that an account is fake or genuine.

## License

MIT License — see [LICENSE](LICENSE).
