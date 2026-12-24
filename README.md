# SkyTriage

**AI-assisted defect triage for aviation maintenance.** Paste a mechanic's defect write-up and SkyTriage predicts which aircraft system it belongs to, with a calibrated confidence score, the words that drove the answer, and a short list of alternatives when it is unsure.

Built on 185,520 real FAA Service Difficulty Reports (2024 to 2026).

> **Advisory only.** SkyTriage never replaces the official Airworthiness Directive, approved maintenance data, or a certified mechanic's judgement.

![SkyTriage demo: a prediction with the words that drove it](docs/demo.png)

---

## Why this project

Maintenance teams describe defects in free text full of shorthand ("MLG ACTR LKG AT FWD FITTING"). Turning that into structured, searchable knowledge is slow and manual. SkyTriage is a decision-support system for that job.

**Working now**

- **Classification:** which aircraft system (ATA chapter) is affected
- **Calibrated uncertainty:** how far to trust each prediction, and what else it could be
- **Word-level explanations:** which words in the report drove the prediction

**Planned**

- **Similar-case retrieval:** has this happened before, and what fixed it
- **AD compliance checks:** which Airworthiness Directives may apply to a specific aircraft
- **Trend detection:** which problems are becoming more common
- **Verified explanations:** every flag explained in plain English, checked against its evidence

## Results so far

All numbers are on **2026 reports the model never saw** (time-based split: train on Jan 2024 to Jun 2025, tune on Jul to Dec 2025, test on Jan to Nov 2026).

### Classification (51,788 test reports, 50+ aircraft systems)

| Model | Macro-F1 | Accuracy |
| --- | --- | --- |
| Always predict the most common system | 0.011 | 36.5% |
| **TF-IDF (word + character n-grams) + logistic regression** | **0.624** | **91.4%** |

Macro-F1 weights every aircraft system equally, so it exposes weaker performance on rare systems that accuracy hides. Fuselage alone is 38% of reports.

This baseline is refitted on the training and tuning periods. The calibrated model behind the API is trained on the training period only, because calibration needs the tuning period, and scores 90.9% accuracy on the same test reports.

### Calibration

| | Expected Calibration Error (lower is better) |
| --- | --- |
| Raw model | 0.062 |
| **After temperature scaling (T = 2.32)** | **0.017** |

The raw model was overconfident. Temperature scaling cut calibration error by 73% without changing a single prediction, so "80% sure" now means right about 80% of the time.

### Conformal prediction sets

| Coverage target | Coverage on 2026 data | Average set size |
| --- | --- | --- |
| 90% | 90.9% | 1.00 |
| **95%** | **94.3%** | **1.12** |

At 90% the sets collapsed to single answers because accuracy already exceeded the target, so the system uses 95%: most reports get one confident answer, and uncertain ones get a short "could also be" list. The small shortfall against 95% may come from drift between 2025 and 2026 reports, which could be reduced by periodic recalibration.

## Try it

You need Python 3.12. The demo does not need a database, Docker or a `.env` file.

```bash
# 1. Setup
git clone https://github.com/Purvab07/SkyTriage.git && cd SkyTriage
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" scikit-learn==1.10.0

# 2. Data: download the yearly SDR CSVs from https://www.faa.gov/av-info/download_SDR
#    into data/raw/ as SDR-2024.csv, SDR-2025.csv and SDR-2026.csv, then clean them
python -m pipelines.ingest_sdr --no-db

# 3. Train (about a minute on a recent MacBook)
python -m ml.train_calibrated --conformal-alpha 0.05

# 4. Run
uvicorn app.main:app --reload
```

- Demo page: http://localhost:8000/demo
- Interactive API docs: http://localhost:8000/docs

**Optional:** to load the reports into Postgres as well, start Docker Desktop, run `docker compose up -d db`, then run `python -m pipelines.ingest_sdr` without `--no-db`. To reproduce the baseline comparison, run `python -m ml.train_baseline`.

### Run with Docker

Train the model first (steps 1 to 3 above). It is too large for GitHub, so the container reads it from your `models/` folder.

```bash
docker build -f infra/Dockerfile.api -t skytriage .
docker run --rm -p 8000:8000 -v "$(pwd)/models:/srv/models:ro" skytriage
```

### API example

```bash
curl -X POST http://localhost:8000/v1/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "MLG ACTUATOR LEAKING HYD FLUID. REPLACED SEAL."}'
```

```json
{
  "top": {"chapter": "29", "name": "Hydraulic Power", "probability": 0.9826},
  "prediction_set": [{"chapter": "29", "name": "Hydraulic Power", "probability": 0.9826}],
  "coverage_target": 0.95,
  "confident": true,
  "influential_words": [
    {"word": "HYD", "influence": 14.49},
    {"word": "LEAKING", "influence": 1.83},
    {"word": "REPLACED", "influence": 0.71},
    {"word": "MLG", "influence": 0.25}
  ],
  "model_version": "20261224-130959",
  "advisory": "Advisory only. Confirm with the official AD, approved maintenance data and a certified mechanic before acting."
}
```

This example also shows a limitation. The write-up mentions a main landing gear (MLG) actuator, so Landing Gear is a plausible answer too, but `HYD` pulls the model firmly towards Hydraulic Power. `influential_words` makes that visible to the person checking the result. The demo page highlights these words and also re-runs the report without the strongest one: without `HYD`, the answer changes to Doors at only 37%.

`confident` is true only when there is a single candidate and its calibrated probability clears the cascade threshold (0.85). Later, low-confidence cases will be routed to deeper analysis instead of the fast path.

## How it works

```
FAA SDR CSVs ─► ingest + clean + validate ─► Parquet (185,520 reports), optionally Postgres
                                                    │
                                         time-based split (no future leakage)
                                                    │
                      TF-IDF + logistic regression ─► temperature scaling ─► conformal sets
                                                    │
                                     versioned model bundle (models/*.joblib + metadata)
                                                    │
                       FastAPI  POST /v1/classify ─► prediction + influential words ─► demo page / API clients
```

## Key design decisions

- **Time-based evaluation, not random splits.** In real use the model always sees future reports. A random split lets it peek at reports from the same week and inflates scores.
- **Each data slice has one job.** Training data fits the model, the first half of the tuning period fits the temperature, the second half fits the conformal threshold, and 2026 data is only used for scoring.
- **Features vs. keys.** Serial and tail numbers are never model inputs (that would memorize aircraft instead of learning patterns). They are kept as keys for AD effectivity and repeat-defect detection. Part name and condition are kept out of the classifier because they leak the label.
- **Bad values are blanked, not dropped.** 80 reports claim impossible flight hours; the value is cleared and logged, but the rest of each report is kept.
- **Idempotent ingestion.** Re-running the pipeline never creates duplicates.
- **Explanations by leaving words out.** Each word is removed in turn and the report is re-scored. A word's influence is how much the winner's lead over the runner-up shrinks. It needs no extra model, but it tests one word at a time, so it can miss words that only matter together.
- **Portable model artifacts.** The model bundle class lives in its own module, so saved models load in any process. A regression test trains from the command line and loads in another process to keep it that way.
- **Fail clearly.** A missing or unreadable model returns a 503 with instructions, not a crash.

More detail: [`docs/data_notes.md`](docs/data_notes.md).

## Data

FAA Service Difficulty Reports, public yearly downloads. About 96% of reports concern transport-category aircraft (Boeing, Airbus, Bombardier, Embraer), so the system targets regional and charter operators first; similar-case search is thin for light training aircraft.

## Testing

```bash
ruff check .
pytest                      # 58 tests
```

Covers cleaning and validation rules, cross-file de-duplication, time-split leakage, calibration and conformal maths, word influence, end-to-end training on a small synthetic dataset, the API (success, low confidence, invalid input, missing model), and an idempotent database load against a throwaway table. The database test skips automatically when Postgres is not running. GitHub Actions runs lint and tests on every push to `main` and on pull requests.

## Project structure

```
app/         FastAPI service: routes, schemas, services
pipelines/   Data ingestion and cleaning
ml/          Training, calibration, conformal prediction, explanations, model bundle
eval/        Evaluation code and saved reports from key training runs
tests/       Unit and integration tests
infra/       Dockerfile for the API
docs/        Data notes and demo screenshot
```

## Roadmap

- [x] SDR ingestion, cleaning and validation
- [x] Baseline classifier with time-based evaluation
- [x] Temperature-scaling calibration and conformal prediction sets
- [x] `/v1/classify` API and demo page
- [x] Word-level explanations in the API and on the demo page
- [ ] Shorthand normalization, measured against the baseline
- [ ] Similar-case search (hybrid keyword + embedding retrieval, effectivity filter)
- [ ] AD ingestion and effectivity rule parsing
- [ ] Full `/v1/triage` with "why flagged" evidence and verified LLM explanations
- [ ] Fleet trend detection (clustering + change-point detection)
- [ ] Cost-aware model cascade, monitoring, CI evaluation gates
- [ ] Web UI for operators
