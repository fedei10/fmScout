# Football Intelligence · ScoutIQ

Local football analytics for a TEK-UP machine learning project. Explore player profiles, classify broad outfield roles, search for similar styles and estimate next-season goals plus assists per 90. Python 3.12, scikit-learn, Streamlit and MLflow run on CPU.

## What the experiment found

The supplied export covers 2,653 observations across 2024/25 and 2025/26. Model choices use five-fold development scores. Each holdout contains players excluded from that task's fitting and tuning.

| Question | Validation choice | Holdout result | Reference |
|---|---|---|---|
| Who plays where? | Logistic regression | 0.8611 macro F1 on 264 players | Majority dummy 0.2188 |
| Do profiles persist? | Twelve features, cosine | 82.72% Hit@10 on 162 identities | Three features 45.68% |
| Can we forecast G+A /90? | Random forest | 0.0945 MAE on 162 players | Persistence 0.1184 |

The forest classifier narrowly led on test macro F1 but lost on validation. The choice stayed fixed. Identity retrieval is a proxy for stable characteristics. The regression result concerns eligible returners in one transition. It does not establish performance on another future season.

[Classification card](reports/model_cards/classification.md) · [Scouting card](reports/model_cards/scouting.md) · [Regression card](reports/model_cards/regression.md)

## Getting started

Run commands from the repository root. Use an editable installation so scripts, notebooks and the app share the same local package, YAML and data directories. This checkout already has a Linux environment named **venv**. For a new checkout use the commands below. Python 3.12 with venv support is required. Installation needs access to the Python packages. Execution requires no external data service or paid API.

**Dataset prerequisite.** Place the original file at `data/raw/scoutiq_players.csv` if absent. Git excludes raw and processed data, models and SQLite. The file cannot be reconstructed from the code. Confirm the [schema, source limits and fingerprint](docs/dataset.md). The full pipeline writes generated reports and artifacts again, leaving the original CSV unchanged. MLflow retains run history and creates new registry versions.

### Ubuntu

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python scripts/prepare_data.py
python scripts/train_classification.py
python scripts/build_scouting.py
python scripts/train_regression.py
python scripts/track_experiments.py
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Start each service in a separate terminal with the same environment activated.

```bash
source .venv/bin/activate
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

```bash
source .venv/bin/activate
python -m streamlit run app/Home.py --server.port 8501
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python scripts/prepare_data.py
python scripts/train_classification.py
python scripts/build_scouting.py
python scripts/train_regression.py
python scripts/track_experiments.py
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Open two terminals at the project root. These commands use the virtual environment directly.

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/Home.py --server.port 8501
```

If activation is unavailable, use `.\.venv\Scripts\python.exe` for every Python command. Rebuild on the target machine because environments and MLflow artifact URIs are machine-specific.

### Shortcuts and project tour

On either OS, `python scripts/evaluate_all.py` replaces the five preparation, training and tracking commands above. With GNU Make and an activated environment use `make all`, `make test`, `make lint`, `make app` and `make mlflow`. The optional `.env.example` documents job count and log settings. Copy to `.env` to customize them. Defaults use two search workers and seed 42.

1. Open [ScoutIQ](http://127.0.0.1:8501) for seven views. Try changing seasons, comparing two players in the same role and filtering the shortlist. Performance Prediction starts with held-out players. Turning the filter off also allows hypothetical forecasts for players without an eligible follow-up.
2. Open [MLflow](http://127.0.0.1:5000). Choose Football_Position_Classification, Football_Player_Scouting or Football_Performance_Regression. Compare runs within a task and inspect the selected_by_cv tag, search CSVs, evaluation artifacts and parameters. The registry stores selected supervised pipelines. The scouting run stores the scaler, scoring code and settings.
3. Start `python -m jupyterlab` and work through [the notebooks](notebooks) in filename order. The original numbering is preserved. Select the installed project kernel. Running `python scripts/check_notebooks.py` executes each notebook in a fresh kernel and refreshes its saved outputs. Save pending notebook edits first.
4. Inspect [CRISP-DM methodology](docs/methodology.md), [architecture and lifecycle diagrams](docs/architecture.md) and [oral defense notes](docs/presentation.md).

## Implementation map

| Location | Responsibility |
|---|---|
| configs | Source, features, grids, evaluation settings and MLflow storage |
| src/scoutiq/data and features | Validation, one-to-one joining, rates, allowlists and fold transformations |
| src/scoutiq/models and pipelines | Candidate construction, search, selection, reporting and inference |
| data/processed | Shared profiles, task populations and persisted player splits |
| reports/metrics | Source audit, comparison tables, predictions, importances and group errors |
| reports/figures | Confusion matrices, regression diagnostics and permutation plots |
| artifacts/models | Complete supervised pipelines and fitted scouting transformations |
| mlflow.db and mlartifacts | Local experiment metadata, registry and run files |
| app | Cached data and pipeline loading, Plotly and Streamlit views |
| tests | Unit tests on small subsets of the real local file and integration checks on generated artifacts |

Only load trusted local Joblib and MLflow models. Update the reports and review the static model cards and methodology after a data or configuration change. Training time includes search and refit and varies by machine. Negative MAE values in raw GridSearchCV results follow sklearn's maximization convention. Comparison tables convert them back to positive errors.
