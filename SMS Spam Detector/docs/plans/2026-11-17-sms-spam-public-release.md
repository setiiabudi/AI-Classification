# SMS Spam Public Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a reproducible, honest English-SMS spam classifier with a publishable GitHub repository and Gradio demo; Indonesian SMS support follows in a separate release.

**Architecture:** Preserve the existing grouped holdout and scikit-learn pipeline. Select a candidate with grouped validation on training data only, seal the saved model to the split manifest, generate a machine-readable evaluation report, and let Gradio read that report without hard-coded metrics. Keep view styling separate from inference and show uncalibrated results without confidence percentages.

**Tech Stack:** Python 3.11 on WSL for local tests, scikit-learn 1.9.1, pandas 3.1.1, Gradio 6.32.0, joblib 1.6.0, matplotlib 3.11.2, seaborn 0.13.2, unittest, GitHub Actions, Hugging Face Spaces (Gradio SDK).

---

## File map and constraints

- Modify `src/train.py`: a callable training workflow and grouped training-only candidate selection; preserve `src/spam_split.py` manifest behavior.
- Modify `src/predict.py`: validated, cached, checksum-verified inference; create `tests/test_predict.py`.
- Modify `src/evaluation.py`: verified metrics JSON plus existing confusion-matrix image; create `tests/test_evaluation.py`.
- Create `src/report.py`: strict loading of current metrics for UI; test in `tests/test_evaluation.py`.
- Modify `app.py`: Gradio controls, plain-language results, evaluation section, failure/loading states; create `assets/app.css` by extracting/cleaning existing CSS; create `tests/test_app.py`.
- Modify `tests/test_spam_split.py`: remove absolute temporary directory; add candidate-selection tests in `tests/test_train.py`.
- Modify `requirements.txt`, `README.md`; create `.gitignore`, `.github/workflows/tests.yml`, and deployment metadata in `README.md` if choosing a Hugging Face Space. Keep code/data/model artifacts separate so publication can exclude any artifact whose permissions are unclear.

Environment note: `py -m unittest discover -s tests -v` fails at scikit-learn import because this Windows environment blocks a DLL via Application Control. A separate `.venv-linux/` in WSL Python 3.11 can run the suite; see `docs/SETUP-LINUX.md`. Git was initialized with a local baseline commit after the owner's approval, with data/model artifacts excluded. Do not push or publish without renewed explicit approval and account access.

## Task order

1. Make test paths portable and establish a working verification environment.
2. Harden and test inference behavior.
3. Select a model using training-only grouped validation and record provenance.
4. Generate verified evaluation artifacts and safely load them into the UI.
5. Rebuild Gradio states and split visual styles from application code.
6. Document, configure CI/hosting, check distribution rights, and verify the release.

### Task 1: Portable tests and environment

**Files:** Modify `tests/test_spam_split.py:47-54`; create `.gitignore`; later update `requirements.txt` in Task 6.

- [ ] **Step 1: Establish baseline.** Run `py -m unittest discover -s tests -v`. Expected on the current host: `ImportError: DLL load failed ... Application Control policy has blocked this file`, before any assertion. Identify an interpreter/container/CI environment allowed to import scikit-learn; do not modify application logic to hide the import failure.
- [ ] **Step 2: Add portability regression.** In `tests/test_spam_split.py` replace the fixed `dir=...` argument with the OS default:

```python
with tempfile.TemporaryDirectory() as temp:
    metadata_path = Path(temp) / "spam_split.json"
```

- [ ] **Step 3: Verify in the allowed environment.** Run `python -m unittest discover -s tests -v` (or `py -m unittest discover -s tests -v` on Windows). Expected: all original five tests pass when imports are permitted; if the saved model version/checksum differs, inspect the manifest before any retraining.
- [ ] **Step 4: Review the existing `.gitignore`** after the baseline commit. Preserve the exclusions for SMS CSV, model, manifest, and generated outputs until their provenance and distribution rights are settled; preserve these environment entries:

```gitignore
__pycache__/
*.py[cod]
.venv/
.venv-linux/
.pytest_cache/
.gradio/
```

### Task 2: Validated inference without repeated model loading

**Files:** Create `tests/test_predict.py`; modify `src/predict.py` and `src/spam_split.py` only if a public checksum verifier is needed.

- [ ] **Step 1: Write failing tests** with `unittest.mock.patch` around `src.predict.joblib.load`, `src.predict.MODEL_PATH`, and metadata verifier. Assert that `predict_message(None)`, `predict_message("   ")`, and `predict_message("x" * 2001)` raise `ValueError`; a valid message predicts, and two calls load the model only once. Assert a mismatched model checksum raises `ValueError` before `joblib.load` runs. Use a `TemporaryDirectory()` and write dummy model bytes plus manifest metadata there; never deserialize user-uploaded files.
- [ ] **Step 2: Run** `python -m unittest discover -s tests -p "test_predict.py" -v`. Expected: missing length validation, caching, or checksum check makes tests fail (not just import failure).
- [ ] **Step 3: Implement the narrow public verifier** in `src/spam_split.py` and reuse it from `load_spam_split` and inference:

```python
def verify_model_artifact(model_path=MODEL_PATH, manifest_path=MANIFEST_PATH):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("model_sha256")
    if not expected or hashlib.sha256(model_path.read_bytes()).hexdigest() != expected:
        raise ValueError("SMS model checksum does not match the split metadata")
    if manifest.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("Scikit-learn version differs from the saved SMS model")
    return manifest
```

- [ ] **Step 4: In `src/predict.py`,** use `@functools.lru_cache(maxsize=1)` on `load_model()`, call `verify_model_artifact(MODEL_PATH, MANIFEST_PATH)` before `joblib.load(MODEL_PATH)`, and reject non-string/blank/>2,000-character input before calling `load_model()`. Keep existing `(prediction, probabilities)` return contract until the UI is changed. Do not cache failed loads. Import `MANIFEST_PATH` and `verify_model_artifact` from `src.spam_split`, allowing direct-script import as needed.
- [ ] **Step 5: Verify** `python -m unittest discover -s tests -v`. Expected: tests pass in the working environment; clear `load_model.cache_clear()` between isolated test cases.

### Task 3: Candidate selection on training data only

**Files:** Create `tests/test_train.py`; modify `src/train.py` and `src/spam_split.py:156-162`.

- [ ] **Step 1: Add failing tests.** Assert the candidate ranker prefers highest recall among candidates whose mean precision is at least 0.90; resolve ties by mean F1, then prefer baseline alpha 1.0. Assert the grouped CV function never places an identical `Message` in both fold sides; assert importing `src.train` neither creates files nor starts training.
- [ ] **Step 2: Run** `python -m unittest discover -s tests -p "test_train.py" -v`. Expected: candidate selector and no-import-side-effect tests fail.
- [ ] **Step 3: Refactor `src/train.py`** into `select_alpha(X_train, y_train)` and `train_model()` under `if __name__ == "__main__": train_model()`. Evaluate exactly three `MultinomialNB(alpha=...)` candidates (1.0 baseline, 0.5, 0.25) inside the same `Pipeline([("tfidf", TfidfVectorizer()), ("classifier", MultinomialNB(alpha=alpha))])` using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` and `groups=X_train`. Each fold fits a new pipeline on fold training texts and computes spam precision, recall, and F1 on fold validation texts. Aggregate each metric by arithmetic mean; rank eligible candidates using `(mean_recall, mean_f1, alpha == 1.0)`; if no candidate reaches precision 0.90, use baseline alpha 1.0. Never reference `X_test` or `y_test` in selection.

```python
def rank_candidates(scores):
    eligible = [row for row in scores if row["precision"] >= 0.90]
    return max(eligible, key=lambda row: (row["recall"], row["f1"], row["alpha"] == 1.0))["alpha"] if eligible else 1.0

folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for alpha in (1.0, 0.5, 0.25):
    metrics = []
    for tr, va in folds.split(X_train, y_train, groups=X_train):
        pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", MultinomialNB(alpha=alpha))])
        pipeline.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = pipeline.predict(X_train.iloc[va])
        metrics.append(precision_recall_fscore_support(y_train.iloc[va], pred, labels=["spam"], zero_division=0)[:3])
    rows.append({"alpha": alpha, **{key: sum(float(m[i][0]) for m in metrics) / len(metrics)
                                 for i, key in enumerate(("precision", "recall", "f1"))}})
chosen = rank_candidates(rows)
```
- [ ] **Step 4: Update `record_model_checksum(selection=None)`** to store `model_selection = {"method": "train-only-grouped-5-fold", "candidate_alphas": [1.0, 0.5, 0.25], "chosen_alpha": chosen, "cv_scores": scores}` alongside the SHA-256. Preserve the existing manifest assignments and metadata. Pass the exact selection record from `train_model()` after fitting on all `X_train`.
- [ ] **Step 5: Run** `python -m unittest discover -s tests -v`, then `python -m src.train`, then `python -m src.evaluation`. Expected: tests pass and manifest checksum matches the newly trained model. If the host still blocks DLL loading, perform these commands in an allowed environment and report that limitation explicitly; don't overwrite verified artifacts from an unverified host.

### Task 4: Verified report, no stale metrics

**Files:** Create `tests/test_evaluation.py`, `src/report.py`; modify `src/evaluation.py`.

- [ ] **Step 1: Add failing tests.** Construct a temporary JSON report with schema below and a temporary manifest. Assert `load_report(report_path, manifest_path)` accepts matching SHA-256s, rejects mismatched `model_sha256` or `dataset_sha256`, and returns `None` if the report is absent; assert `evaluate_model()` writes false-negative count `cm[1][0]` and false-positive count `cm[0][1]` into its output. Mock data/model for the latter; leave the existing split-verification test intact.
- [ ] **Step 2: Run** `python -m unittest discover -s tests -p "test_evaluation.py" -v`. Expected: missing report loader or fields cause failure.
- [ ] **Step 3: Create `src/report.py`** with a strict reader. Use `Path.read_text(encoding="utf-8")`, `json.loads`, and compare both SHA keys to manifest; if a file is missing return `None`, if metadata is malformed or mismatched raise `ValueError` so UI can show “evaluasi tidak tersedia”. Report structure:

```python
def load_report(report_path, manifest_path):
    if not report_path.is_file() or not manifest_path.is_file():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("model_sha256", "dataset_sha256"):
        if not report.get(key) or report[key] != manifest.get(key):
            raise ValueError("Evaluation report does not match saved model or dataset")
    required = ("test_samples", "spam_precision", "spam_recall", "spam_f1",
                "false_negative", "false_positive", "confusion_matrix")
    if any(key not in report for key in required):
        raise ValueError("Evaluation report is incomplete")
    return report
```

```json
{"model_sha256":"191b62d13ae9038278f68119a0275bc5ee66318806cd82b986923b1184eab28a","dataset_sha256":"1f0573aa3e3e8f5b37a753a454058a9ef9ebb981bcabeeb7ef43cdccedaecf29","test_samples":1115,"spam_precision":1.0,"spam_recall":0.64,"spam_f1":0.78,"false_negative":54,"false_positive":0,"confusion_matrix":[[965,0],[54,96]]}
```

- [ ] **Step 4: Extend `evaluate_model()`**: call `load_spam_split(df, verify_model=True)` before `joblib.load(MODEL_PATH)`; reuse the existing computed metrics and `cm`; after generating the image, read the verified manifest and write `outputs/evaluation.json` with the exact keys above using `json.dumps(..., indent=2)`. Convert NumPy numbers to Python `int`/`float`; keep existing CLI report. Do not modify `models/spam_split.json` while evaluating.
- [ ] **Step 5: Run** `python -m unittest discover -s tests -v` and `python -m src.evaluation`; inspect `outputs/evaluation.json` and compare its counts with the printed matrix and model checksum. Expected: matches; report should refuse a stale model hash.

### Task 5: Accessible Gradio UI and dedicated styles

**Files:** Create `tests/test_app.py` and `assets/app.css`; modify `app.py`.

- [ ] **Step 1: Add failing view tests.** Patch `app.predict_message` and assert `detect_spam(None)`, blank strings, and >2,000-character strings return visible Indonesian validation text; assert ham text does not contain “aman”/“safe”, and successful results do not render a percent sign or confidence meter. Test `render_evaluation(None)` and `render_evaluation(report)` as pure rendering helpers; a missing report says evaluation is unavailable, while a present report shows its verified values without hard-coded metrics.
- [ ] **Step 2: Run** `python -m unittest discover -s tests -p "test_app.py" -v`. Expected: old English copy/percentage and missing report panel fail.
- [ ] **Step 3: Create `assets/app.css`** by moving `CUSTOM_CSS` from `app.py` in small blocks (base/tokens, layout/cards, controls/results, responsive/reduced-motion); retain the trusted bright visual style. Remove `.confidence-*` and `.output-panel textarea` selectors tied to deleted elements, preserve focus-visible and responsive rules. Keep separate CSS sections short enough to audit against Gradio 6 DOM changes.
- [ ] **Step 4: Refactor `app.py`** to load CSS with `Path(__file__).parent.joinpath("assets/app.css").read_text(encoding="utf-8")`; keep `gr.Blocks` and `demo.launch` compatible with pinned Gradio. Replace confidence markup and unused `gr.State` with a text-only classification result; create a small `render_result(label)` helper returning static trusted HTML with `role="status"`. Validation returns `role="alert"`; the input label states 2,000-character limit and English-model scope.

```python
def detect_spam(message):
    if not isinstance(message, str) or not message.strip():
        return '<div role="alert">Masukkan pesan SMS terlebih dahulu.</div>'
    if len(message) > 2000:
        return '<div role="alert">Pesan maksimal 2.000 karakter.</div>'
    try:
        prediction, _ = predict_message(message)
        return render_result(prediction)
    except Exception:
        return '<div role="alert">Prediksi belum tersedia. Coba lagi nanti.</div>'
```

Connect both button click and textbox submit to this **single** HTML result output; no probability state or confidence output remains. Do not interpolate submitted text into the HTML.
- [ ] **Step 5: Add evaluation information:** define `render_evaluation(report)` using numeric fields from the verified dict or a static “Evaluasi belum tersedia” when `report is None`; call `src.report.load_report(OUTPUT_DIR / "evaluation.json", MANIFEST_PATH)` during UI setup, catching `ValueError`/`OSError` to supply `None`. Display spam precision, recall, false negatives/positives, and test sample count. Do not include user-submitted text in HTML or logs. Leave the model exception handler with a generic error message and log only the exception type, not the SMS.
- [ ] **Step 6: Verify** `python -m unittest discover -s tests -v`, `python app.py`; manually check blank, long, spam, ham, load/error, mobile, keyboard focus, and accessibility labels. Expected: no false “safe” claim, no numeric confidence, and no fake metrics. Run browser testing on the local app in an allowed environment before signoff.

### Task 6: Publishable repository and deployment handoff

**Files:** Modify `requirements.txt`, `README.md`; create `.github/workflows/tests.yml`; review `datasets/mail_data.csv`, `models/spam_pipeline.pkl`, `models/spam_split.json`, `outputs/evaluation.json` before distribution.

- [ ] **Step 1: Establish provenance.** Compare source records/checksum against the official SMS Spam Collection at `https://archive.ics.uci.edu/dataset/228/sms+spam+collection`; cite Almeida & Hidalgo (2011), DOI `10.24432/C5CC84`, and the UCI page's CC BY 4.0 license only if the CSV is confirmed derived from that source. UCI lists 5,574 instances while this CSV has 5,572: record why the difference exists before describing the CSV as an exact UCI copy. If origin/permission cannot be established, remove the CSV and potentially trained artifact from public *packaging* after saving private copies; document how to obtain and verify licensed data instead. Do not delete the local dataset or artifacts during the investigation.
- [ ] **Step 2: Pin runtime packages in `requirements.txt`** to the versions verified in CI, starting with:

```text
gradio==6.32.0
pandas==3.1.1
scikit-learn==1.9.1
joblib==1.6.0
matplotlib==3.11.2
seaborn==0.13.2
```

- [ ] **Step 3: Create `.github/workflows/tests.yml`** with triggers `push` and `pull_request`, `actions/checkout`, `actions/setup-python` for Python 3.11 on `ubuntu-latest`, `python -m pip install -r requirements-linux.lock`, `python -m unittest discover -s tests -v`, and `python -m src.evaluation`. Keep CI read-only with respect to hosted services; if data is excluded, arrange a verified dataset download from its licensed source or adjust tests and evaluation so CI remains meaningful rather than silently skipping them.
- [ ] **Step 4: Rewrite `README.md`** with project overview, English-language scope and 64% baseline spam recall (replace with actual final evaluated figure), false-negative caveat, grouped split and previously inspected holdout, dataset source/license and attribution as confirmed, Python 3.11 install/train/evaluate/run/test commands, environment troubleshooting, screenshots only if captured, and links to repository/demo once real URLs exist. Document that the first release does not validate Indonesian SMS or show calibrated confidence.
- [ ] **Step 5: Prepare Spaces metadata** if publishing via the Gradio SDK: add YAML header to a copy of `README.md` in the Space (`sdk: gradio`, `app_file: app.py`, `python_version: 3.11`) and include exactly the runtime files required for inference. On GitHub, document the manual sync steps without claiming an uncreated public URL. Verify that uploaded files exclude private material and unlicensed CSV/model artifacts.
- [ ] **Step 6: Final verification** in a permitted environment: `python -m unittest discover -s tests -v`, `python -m src.train` (only when a verified dataset is available), `python -m src.evaluation`, `python app.py`; compare report/model SHA and UI metrics, test keyboard/mobile and one actual hosted prediction. A successful local-only app is not evidence that public URLs work. GitHub/Space creation and visibility changes require explicit owner authorization and account access.

## Self-review before execution

- Cross-check every item in `docs/specs/2026-11-17-sms-spam-public-release-design.md` against Tasks 1–6, especially English-only claims, no user SMS storage, missing-data UI, dataset permissions, CI, and public URL checks.
- Ensure each test red phase runs on a host that can import scikit-learn; do not label a DLL import error a passing or expected functional test.
- An initial local baseline commit exists with code/docs only; further commits and public pushes remain separate steps. Never force-add ignored dataset/model artifacts without completing the provenance review and obtaining owner approval for publication.
