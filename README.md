# Traffic Congestion Classification — MLOps Lab

A compact, reproducible project for classifying traffic congestion as low,
moderate, or high. It includes EDA, leakage-safe preprocessing, two classifiers,
MLflow tracking, a four-task Prefect flow, tests, a FastAPI endpoint, and Docker
packaging.

## Dataset inspected

The supplied `set3_traffic_congestion.csv` was copied into this folder without
changing the original file. It contains **650 rows and 7 columns**:

| Column | Observed type | Role / observed values |
|---|---|---|
| `hour_of_day` | integer | Feature |
| `day_type` | categorical | `weekday`, `weekend` |
| `rainfall_mm` | numeric | Feature |
| `vehicle_count` | numeric | Feature |
| `road_type` | categorical | `arterial`, `highway`, `residential` |
| `signal_wait_seconds` | numeric | Feature |
| `congestion_level` | categorical | Target: `high`, `low`, `moderate` |

There are no missing values or duplicate rows in the supplied CSV. Target
counts: low 334, moderate 162, high 154. `eda.py` reports the dataset summary
and creates `outputs/congestion_distribution.png` and
`outputs/traffic_relationship.png`.

## Observed evaluation

| Model | Validation accuracy | Macro-precision | Macro-recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7769 | 0.7396 | 0.7350 | **0.7278** |
| Random Forest | 0.6846 | 0.6009 | 0.6138 | 0.6007 |

Logistic Regression was selected using validation macro-F1. On the independent
test split it achieved accuracy 0.7077, macro-precision 0.6606, macro-recall
0.6501, and macro-F1 0.6540.

## Environment and install

The implementation was exercised on Windows with Python 3.14. A project-local
virtual environment reuses the already installed scientific Python packages;
only missing MLflow and Prefect dependencies are installed into that environment.
For a fresh setup, run in PowerShell from this folder:

```powershell
py -3.14 -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins the direct dependencies, and
`requirements-runtime.txt` contains only the packages needed to run the API
container. To restore the CSV from its original location if needed:

```powershell
Copy-Item "$env:USERPROFILE\Downloads\set3_traffic_congestion.csv" .
```

## Run locally

```powershell
.\.venv\Scripts\python.exe eda.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m pytest -q
```

Training creates `model.pkl`, model-comparison confusion matrices under
`outputs/`, and a local SQLite-backed `Traffic_Congestion` MLflow experiment.
Both classifiers are scored on a stratified validation set; the highest
validation macro-F1 selects the model. The selected model is then retrained on
training plus validation rows and scored once on the independent test set.
All imputers, one-hot encoding, and numerical scaling are inside the fitted
scikit-learn pipeline.

The test and CI performance floor is configurable using `MIN_MACRO_F1` and
defaults to **0.55** (macro-F1 on the independent test set). To override it
locally, set an explicit value before running tests:

```powershell
$env:MIN_MACRO_F1 = "0.55"
.\.venv\Scripts\python.exe -m pytest -q
```

GitHub Actions also accepts a repository Actions variable named
`MIN_MACRO_F1`; if unset, it uses the documented 0.55 default. A failed
performance check is reported as a test failure, not silently lowered.

## MLflow tracking

Run training first, then launch the local UI from a second PowerShell terminal:

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), select the
`Traffic_Congestion` experiment, and compare the Logistic Regression and Random
Forest runs. Each run contains its hyperparameters, validation metrics,
confusion-matrix image, and complete fitted pipeline.

## Prefect orchestration

Start the local Prefect API and dashboard in one terminal:

```powershell
.\.venv\Scripts\prefect.exe server start
```

In another terminal, point the flow at that server and execute the four tasks:

```powershell
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
.\.venv\Scripts\python.exe pipeline.py
```

Open [http://127.0.0.1:4200](http://127.0.0.1:4200) to inspect the data-loading,
preprocessing, training, and evaluation task states.

## FastAPI

Start the app after training:

```powershell
.\.venv\Scripts\python.exe app.py
```

Interactive API documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
The following request uses feature values from the first observed dataset row:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
  -ContentType "application/json" `
  -Body '{"hour_of_day":3,"day_type":"weekday","rainfall_mm":14.4,"vehicle_count":797.0,"road_type":"arterial","signal_wait_seconds":52.2}'
```

The response shape is `{"congestion_level":"<predicted class>"}`.

## Docker

The image uses the same pinned NumPy, Pandas, scikit-learn, and Joblib versions
as training, so the serialized model and runtime stay compatible. After Docker
Desktop is running:

```powershell
docker build -t traffic-congestion-api .
docker run --rm -p 8000:8000 traffic-congestion-api
```

Send the same `/predict` request above to verify the container. Docker CI also
builds the image and smoke-tests both the status and prediction endpoints.

## CI/CD and deployment artifact

`.github/workflows/ci.yml` runs on pushes and pull requests. It installs
dependencies, checks Python syntax, runs preprocessing/training/API/performance
tests, builds and smoke-tests the Docker image, and packages
`traffic-congestion-deployment.tar.gz` from the API, model, and runtime files.
The workflow does not push code or publish the package.

The existing Git root is the parent Desktop folder, not this project folder, and
no Git remote is configured. GitHub only discovers workflows at the repository
root, so move the project to its own repository root (or move this workflow to
the chosen repository root) before expecting GitHub Actions to run. After
choosing the intended repository, configure its URL and push explicitly; no
remote or push is created by this project.

## Local verification performed

- EDA completed and generated both requested charts.
- Training and Prefect each completed; the Prefect flow and all four tasks
  reported `Completed`.
- Pytest: **6 passed**. The independent test macro-F1 was 0.6540 against the
  configured 0.55 minimum.
- MLflow UI returned HTTP 200. The experiment contains six finished model runs
  (three per classifier from the direct training, Prefect, and test runs); an
  earlier failed serialization attempt is also retained in the local history.
- FastAPI status and Swagger returned HTTP 200; the example prediction returned
  `{"congestion_level":"low"}`.
- Docker CLI is installed, but Docker Desktop's Linux engine was not running
  (`dockerDesktopLinuxEngine` named pipe unavailable), so local image build and
  container smoke testing could not be performed.
- The workflow YAML parsed and its required stages were checked locally, but a
  GitHub Actions run was not possible because no remote is configured and the
  workflow is nested under the existing parent repository.

Only load `model.pkl` from a trusted source; Joblib uses Python serialization.

## Submission evidence

- [SET 3 execution report (Word)](documentation/SET3_Traffic_MLOps_Execution_Report.docx)
- [Question 1 — EDA and classification screenshots](screenshots/Q1_EDA_Classification/)
- [Question 2 — MLflow screenshots](screenshots/Q2_MLflow/)
- [Question 3 — Prefect screenshots](screenshots/Q3_Orchestration/)
- [Question 4 — CI/CD screenshots](screenshots/Q4_CICD/)
- [Question 5 — FastAPI and Docker screenshots](screenshots/Q5_FastAPI_Docker/)

The report contains 16 genuine figures: 4 for Q1, 3 for Q2, 2 for Q3, 4 for
Q4, and 3 for Q5. Docker's local engine was unavailable; the report distinguishes
that limitation from the successful Docker build and API smoke-test stages in
the recorded GitHub Actions run.
