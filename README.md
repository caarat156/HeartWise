# HeartWise

HeartWise is a proposed educational heart-disease risk simulator. The project aims to let users explore how selected health measurements relate to a machine-learning risk estimate. It is not a diagnostic tool and must not be used to make medical decisions.

## Project status

The repository currently contains the heart-disease dataset, EDA and preprocessing notebooks, an MLflow-tracked model workflow, a FastAPI prediction endpoint with a lightweight browser interface, and a Docker Compose setup for local development.

## Repository contents

```text
data/
  raw/heart.csv                    Source dataset
notebooks/
  01_heart_feature_eda.ipynb       Dataset exploration and quality checks
  02_data_preprocessing.ipynb      Step-by-step validation and cleaning
  03_modeling.ipynb                Cross-validation, holdout evaluation, and MLflow tracking
src/heartwise/
  data_cleaning.py                 Shared schema validation and cleaning rules
  prediction.py                    Validated model loading and single-input scoring
  api.py                           FastAPI endpoints and static page hosting
  static/                          Browser form, JavaScript, and responsive styles
tests/
  test_data_cleaning.py            Cleaning and validation tests
  test_prediction.py               Prediction input and scoring tests
  test_api.py                      API request and response tests
Dockerfile                         Python image for the API and MLflow server
docker-compose.yml                 Local API and MLflow services with persistent storage
.dockerignore                      Excludes notebooks, datasets, and local artifacts
requirements.txt                   Core Python dependencies
requirements-dev.txt               Adds notebook, plotting, and testing dependencies
```

## Dataset and proposed input

The project uses the Kaggle **Heart Failure Prediction Dataset** in `data/raw/heart.csv`. It contains 918 records and the binary `HeartDisease` target. The source data has 11 candidate input features; the proposed simulator would request nine values that are more practical for a user to provide:

- Age and sex
- Chest pain type
- Resting blood pressure
- Cholesterol
- Fasting blood sugar
- Resting ECG
- Maximum heart rate
- Exercise-induced angina

`Oldpeak` and `ST_Slope` are excluded from the proposed user form because they depend on exercise stress-test results. The EDA notebook explores zero cholesterol readings and the row with zero resting blood pressure; the shared cleaner applies the resulting rules in both the preprocessing and modeling notebooks.

## Getting started

Use Python and pip to install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. If `python` is not found on macOS or Linux, use `python3 -m venv .venv` for the first command.

On macOS, LightGBM also needs the OpenMP runtime, otherwise the modeling notebook fails with `Library not loaded: @rpath/libomp.dylib`:

```bash
brew install libomp
```

Run the cleaning validation tests from the project root:

```bash
python -m pytest -q tests/test_data_cleaning.py
```

Run the prediction and cleaning tests together:

```bash
python -m pytest -q tests/test_data_cleaning.py tests/test_prediction.py
```

Run all tests, including the API tests:

```bash
python -m pytest -q
```

Open the notebooks in order—EDA, preprocessing, then modeling—in your notebook editor and select the environment above as the Python kernel. Each notebook can locate the CSV when run from either the project root or the `notebooks/` directory.

## Proposed modeling and evaluation

The modeling notebook compares a majority-class baseline, logistic regression, random forest, and LightGBM. It uses stratified five-fold cross-validation on the training portion to select a candidate by mean ROC-AUC, then evaluates the baseline and selected candidate on the held-out test portion. ROC-AUC is the primary metric; accuracy, precision, recall, and F1 are supporting metrics. The proposal's target is test ROC-AUC of at least 0.85 and recall above 0.85; these are project goals, not guarantees of performance or clinical safety.

The shared cleaner validates the dataset schema, category values, binary fields, and numeric types; it rejects invalid or duplicate records, converts zero cholesterol values to missing, and excludes zero-resting-blood-pressure rows. It does not clip observed outliers or use dataset min/max as clinical limits. Missing feature values are imputed inside the scikit-learn pipeline, which also scales numeric features and one-hot encodes categories. The registered pipeline is loaded by the FastAPI inference service.

## MLflow and Docker

The modeling notebook logs candidate parameters and cross-validation metrics to an MLflow experiment. It logs the final holdout metrics and model artifact, and registers the selected model only if the proposal's ROC-AUC and recall targets pass. This is an experimental quality gate, not evidence of clinical suitability.

By default, notebook runs use `mlflow.db` and `mlartifacts/` in the project root; both are gitignored. After running the modeling notebook, start the local UI from the project root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

The inference module loads a registered model by URI and scores one complete set of nine features. Cholesterol may be unknown (`None`) or zero; zero is treated as the dataset's missing-value sentinel. For the locally registered model, set `MLFLOW_ALLOW_MODEL_CODE_EXECUTION=true` only when loading a model artifact you trust, then use:

```python
from src.heartwise.prediction import (
    load_registered_model,
    predict_heart_disease_probability,
)

model = load_registered_model("models:/HeartWiseRiskModel/1")
probability = predict_heart_disease_probability(
    model,
    {
        "Age": 60,
        "Sex": "M",
        "ChestPainType": "ASY",
        "RestingBP": 130,
        "Cholesterol": None,
        "FastingBS": 0,
        "RestingECG": "Normal",
        "MaxHR": 150,
        "ExerciseAngina": "N",
    },
)
```

The returned value is the model's estimated probability for `HeartDisease=1`, not a diagnosis or clinical risk assessment.

## Docker Compose (local development)

Install and start Docker Desktop first, then run the commands below from the project root. You do not run `Dockerfile` directly: `docker-compose.yml` builds that image and starts the API and MLflow services. MLflow's SQLite backend and model artifacts are stored in the `mlflow_data` named volume, so stopping the containers does not remove registered models.

The Compose MLflow store is separate from any existing local `mlflow.db`. Start its tracking server first:

```bash
docker compose up -d mlflow
docker compose ps
```

Wait until the `mlflow` service is healthy. In VS Code, open `notebooks/03_modeling.ipynb` and select the project's `.venv` kernel. Add and run this Python cell before the notebook's MLflow setup cell:

```python
import os
os.environ["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:5001"
```

Then run the notebook from top to bottom. This sends its runs and registered model to the Docker MLflow server instead of the local `mlflow.db`. Confirm that the `heartwise-model-comparison` experiment and `HeartWiseRiskModel` version 1 appear at `http://127.0.0.1:5001`. Because the tracking URI is HTTP, MLflow stores artifacts through the tracking server's artifact proxy.

Then start the API. MLflow model loading can execute code contained in a model artifact; enable it only for a model you trust:

```bash
MLFLOW_ALLOW_MODEL_CODE_EXECUTION=true \
docker compose up --build -d
docker compose ps
```

On Windows PowerShell, set `$env:MLFLOW_ALLOW_MODEL_CODE_EXECUTION = "true"` before running Compose. The Docker API is at `http://127.0.0.1:8001/` and the MLflow UI is at `http://127.0.0.1:5001/`. The API uses host port 8001 so it can run alongside the local API on port 8000. Both Compose services bind to loopback for local development. Use `docker compose logs -f heartwise` or `docker compose logs -f mlflow` to inspect service logs.

`docker compose down` stops the services but preserves the MLflow volume. Avoid `docker compose down -v` unless you intend to delete the tracking database, registered models, and artifacts.

## Local API

The API loads `models:/HeartWiseRiskModel/1` at startup by default. It uses `MLFLOW_TRACKING_URI` if set, otherwise the project-root `mlflow.db`. To load an MLflow model artifact, MLflow requires code execution to be explicitly allowed; set this only when you trust the locally registered model:

```bash
export MLFLOW_ALLOW_MODEL_CODE_EXECUTION=true
uvicorn src.heartwise.api:app --host 127.0.0.1 --port 8000
```

Run `notebooks/03_modeling.ipynb` first so the model is registered; without it the API still starts, but `/health` reports `model_unavailable` and `/predict` returns 503. Set `HEARTWISE_MODEL_URI` to load a different model version.

Open `http://127.0.0.1:8000/` for the browser form or `http://127.0.0.1:8000/docs` to try the API directly. The service validates all nine features (cholesterol may be omitted or `null`), returns the estimated probability for `HeartDisease=1`, and includes an educational-use disclaimer. It is not a medical assessment.

## Responsible use and limitations

HeartWise is for education and demonstration only. Its output must not be presented as a diagnosis or substitute for professional medical advice. The source dataset is not representative of every population (the proposal notes that it is predominantly male and does not represent Indonesian clinical populations). Any future interface should clearly disclose these limitations and avoid retaining personal identifiers or submitted health values.
