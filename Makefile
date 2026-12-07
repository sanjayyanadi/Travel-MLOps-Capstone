# Convenience commands - run `make help`
PY ?= python
export PYTHONPATH := src

.PHONY: help install train train-regression train-classification train-recommender eda validate \
        test lint api streamlit mlflow-ui docker-build compose-up k8s-deploy k8s-delete azure-provision azure-deploy gate clean

help:            ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-22s %s\n", $$1, $$2}'

install:         ## install all dependencies (dev included)
	$(PY) -m pip install -r requirements-dev.txt

validate:        ## validate the raw datasets
	$(PY) scripts/validate_data.py

eda:             ## exploratory analysis figures + summary
	$(PY) scripts/eda.py

train-regression:     ## train flight price model (MLflow tracked)
	$(PY) -m travel_ml.regression

train-classification: ## train gender classifier
	$(PY) -m travel_ml.classification

train-recommender:    ## fit hotel recommender
	$(PY) -m travel_ml.train_recommender

train: validate train-regression train-classification train-recommender gate  ## full training run

gate:            ## enforce quality gates
	$(PY) scripts/quality_gate.py --model regression --baseline models/champion/flight_price_model.json
	$(PY) scripts/quality_gate.py --model classification --baseline models/champion/gender_model.json

test:            ## run unit + API tests
	$(PY) -m pytest

lint:            ## flake8
	$(PY) -m flake8 src api scripts tests streamlit_app

api:             ## run the Flask API on :5000 (dev server)
	$(PY) -m api.app

streamlit:       ## run the Streamlit app on :8501
	streamlit run streamlit_app/app.py

mlflow-ui:       ## MLflow UI on :5001 for the local ./mlruns store
	mlflow ui --backend-store-uri ./mlruns --port 5001

docker-build:    ## build API and Streamlit images
	docker build -f docker/Dockerfile.api -t travel-ml-api:latest .
	docker build -f docker/Dockerfile.streamlit -t travel-ml-streamlit:latest .

compose-up:      ## run MLflow + API + Streamlit locally
	docker compose up --build

k8s-deploy:      ## deploy to the current kubectl context
	kubectl apply -k kubernetes/
	kubectl -n travel-ml rollout status deployment/travel-ml-api

k8s-delete:      ## remove the deployment
	kubectl delete -k kubernetes/

clean:
	rm -rf .pytest_cache **/__pycache__ reports/runs

azure-provision: ## one-time Azure setup: ACR, AKS, Key Vault, Blob, ingress, cert-manager
	bash scripts/azure/provision.sh

azure-deploy:    ## build, push to ACR, deploy to AKS and smoke test (needs AZ_* env vars)
	bash scripts/azure/deploy.sh
