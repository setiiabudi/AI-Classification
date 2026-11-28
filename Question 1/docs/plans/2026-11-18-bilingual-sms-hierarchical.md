# Bilingual SMS Hierarchical Classification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Local app with explicit Indonesian/English choice, top-level Spam/Ham, and trustworthy subtype detail for Indonesian Spam.

**Architecture:** Keep `src/spam_split.py` and its baseline artifacts intact. New source loaders and grouped splits produce language-specific TF-IDF models with source checksums; Indonesian has binary and spam-subtype stages. UI maps the model output to a binary badge and optional explanation, and loads only trusted local artifacts. Email translations are used only for separate diagnostics and optional binary training when training-only validation supports it.

**Tech Stack:** Python 3.11 WSL, pandas 3.1.1, scikit-learn 1.9.1, joblib 1.6.0, Gradio 6.32.0, unittest.

---

## File responsibilities

- `src/bilingual_data.py`: read/validate each CSV, normalize labels, deduplicate and check conflicting labels, select English rows and Indonesian SMS; protect legacy test groups.
- `src/bilingual_train.py`: grouped splits, training-only comparison for `spam.csv`, training/serialization/checksum of English, Indonesian binary, Indonesian subtype models; manifest includes source hashes and split membership.
- `src/bilingual_predict.py`: verify manifest/model SHA-256, load models once, validate input, classify by explicit language, abstain from unsupported subtype claims.
- `src/bilingual_evaluation.py`: report English and Indonesian held-out metrics, category confusion matrix, false negatives/false positives, and out-of-domain email diagnostic.
- `app.py`: language choice, input and binary result + subtype without uncalibrated percentages; preserve existing responsive CSS where practical.
- `tests/test_bilingual_data.py`, `tests/test_bilingual_train.py`, `tests/test_bilingual_predict.py`, `tests/test_bilingual_evaluation.py`, `tests/test_app.py`: behavior-focused regressions; preserve `tests/test_spam_split.py`.
- `README.md`: instructions for local retraining/evaluation and warnings about translated email dataset and unpublished local artifacts.

## Tasks

### Task 1: Source preparation and leakage prevention

- [ ] Write failing tests for label mapping (`normal`→ham, `promo`/`penipuan`→spam), 1,143 SMS preservation before deduplication, missing/invalid labels, conflicting labels, and exclusion of every saved English test text from all new English training rows.
- [ ] Run `wsl --exec .venv-linux/bin/python3 -m unittest discover -s tests -p "test_bilingual_data.py" -v` and confirm behavior failures.
- [ ] Implement `src/bilingual_data.py`: only selected columns `label,text,lang` from merged; only `en/english`, valid ham/spam, nonblank and <=2,000 characters; normalize Indonesian `Teks,label`, group by exact text, fail on conflicting labels, deduplicate matching pairs; save SHA-256 of all original CSVs in manifest. Keep existing legacy test membership from `load_spam_split` for exclusion.
- [ ] Run tests for data and baseline split. No new data or model files enter Git (already ignored).

### Task 2: Train-only splits, binary and subtype models

- [ ] Add tests: train/test message hashes disjoint, every English legacy test group excluded from training, class counts nonzero, spam subtype trained only on `promo/penipuan`, and optional email augmentation selected exclusively from SMS *training* folds. Assert no email diagnostic test sample is used for training.
- [ ] Verify red with `wsl --exec .venv-linux/bin/python3 -m unittest discover -s tests -p "test_bilingual_train.py" -v`.
- [ ] Implement grouped stratified 5-fold SMS split (seed 42, first fold held out). English legacy holdout stays held out; unique merged English rows get their own grouped holdout; other English rows join old training after label conflict checks. Indonesian SMS binary and subtype use separate TF-IDF + MultinomialNB pipelines. Split email corpus by exact text before candidate comparison; compare SMS-only with SMS+email-training binary pipeline through training-only grouped folds, choosing augmentation only if mean spam recall improves and mean ham false-positive rate does not worsen by more than 0.03. Never use SMS or email heldout for that choice.
- [ ] Save new model files and a JSON manifest with dataset SHA-256, split hash lists, sklearn version, chosen augmentation flag, model hashes, and subtype decision threshold chosen on training folds (fallback `unknown` for ambiguous subtype, not a trained third spam category). Persist with deterministic ordering; never overwrite baseline model/split.
- [ ] Verify unit tests and train once using `.venv-linux/bin/python3 -m src.bilingual_train`; inspect model hashes and class counts before evaluation.

### Task 3: Verified prediction and reports

- [ ] Write tests for input blank/>2,000 characters, unsupported language, missing or mismatched model checksum, ham without subtype, English spam with unknown subtype, Indonesian spam with promo/penipuan/unknown, and no raw SMS in error messages.
- [ ] Verify red, implement `src/bilingual_predict.py` reading only local fixed model paths, verifying checksums/version before joblib.load, caching loads, and returning `{label: 'spam'|'ham', detail: 'promo'|'penipuan'|'unknown'|None}`.
- [ ] Write evaluation tests for separate English/Indonesian holdouts, zero train/test message overlap, confusion matrix per Indonesian 3-class labels, binary FN/FP, provenance matching, and email out-of-domain metrics labeled clearly. Run red before implementation; implement `src/bilingual_evaluation.py` and save verified JSON report under ignored `outputs/`.
- [ ] Run `wsl --exec .venv-linux/bin/python3 -m src.bilingual_evaluation` and assert report source/model hashes match the manifest. Do not infer SMS quality from the email diagnostic.

### Task 4: UI, documentation, verification

- [ ] Write tests for UI result composition: Spam/Ham primary, subtype only for spam, no 'aman'/confidence-percent claim, empty/error states. Run red in WSL.
- [ ] Update `app.py` to add a labeled language selector (Indonesian default), call `src.bilingual_predict.predict_message(message, language)`, and render safe static HTML for result and detail; don't interpolate user text. Keep explicit input limit, visible warnings, focus styles and reduced motion. Expose demo only locally.
- [ ] Update `README.md` with accurate training/evaluation/run commands and dataset-source limitations. Explain `spam.csv` only auxiliary if validated plus email-domain diagnostic, how the subtype unknown fallback works, and why models/CSV remain ignored from Git.
- [ ] Run full `wsl --exec .venv-linux/bin/python3 -m unittest discover -s tests -v`, `wsl --exec .venv-linux/bin/python3 -m src.bilingual_evaluation`, import/predict smoke tests, and a local HTTP/UI check. Report exact metrics and blockers; do not publish to GitHub or hosting.
