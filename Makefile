PYTHON ?= python
.PHONY: prepare classify scout regress track all test lint notebooks app mlflow
prepare:
	$(PYTHON) scripts/prepare_data.py
classify:
	$(PYTHON) scripts/train_classification.py
scout:
	$(PYTHON) scripts/build_scouting.py
regress:
	$(PYTHON) scripts/train_regression.py
track:
	$(PYTHON) scripts/track_experiments.py
all:
	$(PYTHON) scripts/evaluate_all.py
test:
	$(PYTHON) -m pytest -q
lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
notebooks:
	$(PYTHON) scripts/check_notebooks.py
app:
	$(PYTHON) -m streamlit run app/Home.py
mlflow:
	$(PYTHON) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
