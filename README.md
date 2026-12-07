# ✈️ Travel ML & MLOps Capstone

An end-to-end, production-style machine learning system for the travel and tourism domain. Three datasets (users, flights and hotels) feed three models:

| Use case | Model | Served by | Headline result |
|---|---|---|---|
| **Flight price prediction** | Random Forest regressor (scikit-learn pipeline) | Flask REST API → Docker → Kubernetes | Test RMSE **≈ 0** (R² = 1.000) on known routes; RMSE **172** on *unseen* routes |
| **Gender classification** | Character n-gram + affix Logistic Regression | REST API + Streamlit | F1 **0.75** on unseen first names (behaviour baseline: 0.50) |
| **Hotel recommendation** | Hybrid recommender (personal history + item-item CF + popularity + business rules) | Streamlit app + REST API | HitRate@3 **37.5 %** vs 35.0 % popularity (+7 % lift) |

The models are wrapped in MLOps tooling: **MLflow** for experiment tracking and the model registry, **Airflow** for retraining, gating and drift monitoring, **Jenkins** for CI/CD, **Docker** for packaging, **Kubernetes** for autoscaled serving, and a **Streamlit** app for business users. The platform is **cloud-ready for Microsoft Azure** (AKS + ACR), with an Azure overlay, provisioning and deployment scripts, an Azure path in Jenkins and cloud-readiness tests.

---

## Contents
1. [Architecture](#architecture)
2. [Repository structure](#repository-structure)
3. [Quick start](#quick-start)
4. [Data and how the datasets connect](#data)
5. [Models and results](#models-and-results)
6. [REST API](#rest-api)
7. [MLOps components](#mlops-components)
8. [Cloud deployment (Azure)](#cloud-deployment-azure)
9. [Testing and quality](#testing-and-quality)
10. [Further documentation](#further-documentation)

---

## Architecture

```mermaid
flowchart LR
    subgraph Data
        U[users.csv] & F[flights.csv] & H[hotels.csv]
    end
    subgraph Orchestration["Apache Airflow"]
        V[validate data] --> T[train] --> G{quality gate} -->|pass| P[promote]
        G -->|fail| A[alert]
        D[daily drift check] -->|PSI > 0.25| T
    end
    subgraph Tracking["MLflow"]
        E[experiments & runs] --> R[(model registry<br/>@champion)]
    end
    subgraph CICD["Jenkins"]
        L[lint + tests] --> TR[train + gate] --> B[docker build] --> S[smoke test] --> K[kubectl rollout]
    end
    subgraph Serving["Kubernetes (namespace travel-ml)"]
        API[Flask API pods<br/>HPA 2-10] --- SVC[Service]
        ST[Streamlit app]
    end
    Data --> V
    T --> E
    P --> R
    TR --> E
    K --> API
    ST -->|REST| SVC
    Client[(Client apps)] -->|POST /predict/flight-price| SVC
```

**Request flow (real-time inference):** client → Kubernetes Service → one of the API pods (Gunicorn worker) → request validation (`api/schemas.py`) → the model, which is loaded once at start-up (`src/travel_ml/inference.py`) → JSON response with the prediction, the model version and a request ID. Each request updates the latency and count metrics served at `/metrics`.

## Repository structure

```text
travel-mlops-capstone/
├── config/config.yaml          # single source of truth: paths, hyper-parameters, quality gates
├── data/raw/                   # users.csv, flights.csv, hotels.csv (not committed - see data/README.md)
├── src/travel_ml/              # reusable ML library
│   ├── data.py                 #   loading, schema + business-rule validation, joins
│   ├── features.py             #   feature engineering
│   ├── regression.py           #   flight price: feature selection, model comparison, evaluation
│   ├── classification.py       #   gender: grouped CV, nested tuning, baseline comparison
│   ├── recommender.py          #   hybrid hotel recommender (model class)
│   ├── train_recommender.py    #   temporal evaluation + weight tuning
│   ├── tracking.py             #   MLflow wrapper (runs, nested runs, registry aliases)
│   └── inference.py            #   predictor services used by API / Streamlit / Airflow
├── api/                        # Flask REST API (app factory, validation, metrics)
├── streamlit_app/              # Streamlit web app
├── docker/                     # Dockerfiles (API, Streamlit)
├── docker-compose.yml          # MLflow + API + Streamlit stack
├── kubernetes/                 # Deployment, Service, HPA, PDB, ConfigMap, Ingress, kustomization
│   └── overlays/azure/         #   AKS overlay: ACR images, HTTPS ingress, zone spreading
├── airflow/dags/               # retraining, travel-models and drift-monitoring DAGs
├── jenkins/Jenkinsfile         # CI/CD pipeline
├── scripts/                    # validate, EDA, quality gate, promote, smoke test, drift check
│   └── azure/                  #   provision.sh (ACR, AKS, Key Vault, Blob) and deploy.sh
├── tests/                      # pytest suite (data, features, schemas, recommender, models, API, cloud manifests)
├── models/                     # trained artefacts + metadata (models/champion = deployed)
├── reports/                    # metrics JSON + figures produced by training
├── notebooks/                  # Colab notebooks: regression, classification, recommender (+ walk-through)
└── docs/                       # architecture, model report, final report, video script, Q&A
```

## Quick start

```bash
# 1. Environment (Python 3.11 or 3.12)
python -m venv .venv && source .venv/bin/activate
make install                      # or: pip install -r requirements-dev.txt

# 2. Data - copy users.csv, flights.csv and hotels.csv into data/raw/
make validate                     # schema + relationship checks

# 3. Train all models (tracked in ./mlruns) and enforce quality gates
make train
make mlflow-ui                    # http://localhost:5001

# 4. Serve
make api                          # http://localhost:5000
make streamlit                    # http://localhost:8501   (export API_URL=http://localhost:5000 to use the API)

# 5. Containers / Kubernetes
make compose-up                   # MLflow + API + Streamlit in Docker
make docker-build && make k8s-deploy   # e.g. on minikube / kind / Docker Desktop

# 6. Cloud (Microsoft Azure) - see docs/cloud_deployment.md
bash scripts/azure/provision.sh        # one-time: ACR, AKS, Key Vault, Blob, ingress, TLS
bash scripts/azure/deploy.sh           # build, push to ACR, deploy to AKS, smoke test
```

Trained artefacts are included in `models/`, so you can run the API, Docker and Kubernetes steps without retraining.

## Data

| Dataset | Rows | Key fields | Used for |
|---|---:|---|---|
| `users` | 1,340 | `code`, company, name, gender, age | gender classification, cold-start recommendations |
| `flights` | 271,888 | `travelCode`, `userCode`, from, to, flightType, price, time, distance, agency, date | flight price regression, home-city detection |
| `hotels` | 40,552 | `travelCode`, `userCode`, name, place, days, price, total, date | hotel recommendation |

```text
users.code ──< flights.userCode        one user → many flight legs
users.code ──< hotels.userCode         one user → many hotel stays
flights.travelCode ── hotels.travelCode   one trip = 2 flight legs (out + return) + 0 or 1 hotel stay
```

Findings from exploration (`python scripts/eda.py`, `reports/eda_summary.json`):
* 135,944 trips, each with exactly 2 legs; 29.8 % of trips include a hotel stay, and the hotel is always in the flight's destination city.
* There are 9 cities and 70 of the 72 possible routes. Each city has exactly one hotel, so recommending a hotel also means recommending a destination.
* The price is **fully determined** by (route, class, agency): 490 unique price configurations, and the price never varies by date. `time` and `distance` are almost perfectly correlated (r = 0.99999).
* Gender: 452 male, 448 female and **440 `none`**. `none` (undisclosed) is treated as a missing label, not as a third class.

## Models and results

All numbers come from `reports/*.json`, which training regenerates. The full analysis is in [`docs/model_report.md`](docs/model_report.md).

### 1. Flight price regression
* **Feature selection:** we compared 5 feature sets with cross-validation. Date features *added* error (RMSE 0.77 vs ≈0), and `time` duplicates `distance`. **Final features: from, to, flightType, agency, distance.**
* **Candidates:** Ridge, Decision Tree, Random Forest and HistGradientBoosting, each logged as a nested MLflow run.
* **Selection rule:** choose the lowest validation RMSE. Models within 0.5 of the best are tie-broken on **unseen-route RMSE** (GroupKFold by route) to favour the model that generalises better.

| Model | Val RMSE | Val R² | Unseen-route RMSE |
|---|---:|---:|---:|
| Ridge | 102.77 | 0.920 | **131.7** |
| Decision Tree | ≈0 | 1.000 | 183.5 |
| **Random Forest (selected)** | **≈0** | **1.000** | 172.2 |
| HistGradientBoosting | 3.15 | 0.9999 | 156.3 |

**Interpretation:** a near-perfect score on known routes is expected, because the data contains a deterministic price table. The meaningful test is pricing a route the model has never seen. On unseen routes the selected model reaches R² 0.75 and MAPE 16 %, and the most important features are distance and class. Ridge extrapolates better to new routes, so it is the recommended fallback when the network expands (see the report).

### 2. Gender classification
* Travel behaviour (age, company, spend, class mix, stays) carries **no signal**: F1 0.50, ROC-AUC 0.49.
* First-name character n-grams plus suffix/prefix tokens with Logistic Regression, evaluated with **5-fold StratifiedGroupKFold grouped by first name** and nested tuning of C:

| Metric (unseen first names) | Value |
|---|---:|
| Accuracy | 0.751 ± 0.045 |
| Precision / Recall (macro) | 0.756 / 0.751 |
| F1 (macro) | **0.750** |
| ROC-AUC | 0.828 |
| Accuracy when names were seen in training | 0.861 |
| Accuracy when confidence ≥ 0.8 (68 % of predictions) | 0.800 |

Responsible use: predictions are probabilistic. They never override a self-declared value and are intended only for aggregate analytics or consented personalisation. The API flags low-confidence results.

### 3. Hotel recommendation
Temporal leave-last-out evaluation on 1,268 users: blend weights are tuned on each user's second-to-last stay and tested on their last stay.

| Strategy | HitRate@3 | NDCG@3 | MRR | Coverage |
|---|---:|---:|---:|---:|
| Random | 0.348 | 0.248 | 0.322 | 100 % |
| Popularity | 0.350 | 0.252 | 0.330 | 33 % |
| **Hybrid (final)** | **0.375** | **0.263** | **0.334** | **100 %** |

The lift is modest (+7 % over popularity) because travellers in this synthetic dataset spread their stays almost uniformly across cities (the top city accounts for 26 % of a user's stays on average). The hybrid design still adds clear product value: personalised reasons, cold-start handling through company popularity, home-city exclusion, budget and "new hotels only" filters, and full catalogue coverage.

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness probe |
| GET | `/ready` | readiness probe (models loaded) |
| GET | `/model/info` | versions, metrics, MLflow run IDs |
| GET | `/metrics` | Prometheus metrics (requests, latency, predictions) |
| POST | `/predict/flight-price` | single object or `{"instances": [...]}` (max 1,000) |
| POST | `/predict/gender` | `{"name": "..."}` or `{"names": [...]}` |
| GET/POST | `/recommend/hotels` | `user_code`, `k`, `max_price_per_day`, `company`, `exclude_visited` |

```bash
curl -X POST localhost:5000/predict/flight-price -H "Content-Type: application/json" \
     -d '{"from":"Recife (PE)","to":"Florianopolis (SC)","flightType":"firstClass","agency":"FlyingDrops"}'
# {"model_version":"…","currency":"BRL","predicted_price":1434.38,"predictions":[…],"request_id":"…"}

curl "localhost:5000/recommend/hotels?user_code=0&k=3&max_price_per_day=300"
```

`distance` is optional; it is filled in from the historical route table. Unknown categories, identical origin and destination, or invalid distances return **HTTP 422** with field-level messages. See [`api/README.md`](api/README.md).

## MLOps components

| Component | What it does here | Guide |
|---|---|---|
| **MLflow** | Parent and nested run per candidate model; parameters, metrics, plots and model signature logged; models registered as `flight-price-regressor` / `gender-classifier`, with the `@champion` alias moved only when the quality gate passes | [`docs/mlflow.md`](docs/mlflow.md) |
| **Docker** | Slim, non-root images for the API (Gunicorn) and Streamlit; health checks; layer caching; Compose stack with an MLflow server | [`docker/README.md`](docker/README.md) |
| **Kubernetes** | 3-replica Deployment with rolling updates (`maxUnavailable: 0`), startup/readiness/liveness probes, resource limits, HPA (2-10 pods at 70 % CPU), PodDisruptionBudget, ConfigMap and Ingress | [`kubernetes/README.md`](kubernetes/README.md) |
| **Airflow** | `flight_price_pipeline` (skips retraining when the data is unchanged → validate → train → gate branch → promote → smoke test → trigger deploy); `travel_models_pipeline` (parallel retraining); `data_drift_monitoring` (daily PSI that triggers retraining) | [`airflow/README.md`](airflow/README.md) |
| **Jenkins** | Lint → tests (JUnit and coverage) → validate → parallel training → quality gate → build → container smoke test → push → `kubectl` rollout → post-deploy check → promote; automatic `rollout undo` on failure. `TARGET=azure` pushes to ACR and deploys to AKS | [`jenkins/README.md`](jenkins/README.md) |
| **Azure (cloud)** | AKS for serving, ACR for images, ingress-nginx + cert-manager for HTTPS, Azure Monitor, Key Vault and Blob Storage (MLflow artefacts) | [`docs/cloud_deployment.md`](docs/cloud_deployment.md) |
| **Streamlit** | Recommendations with reasons and filters, a price estimator with class and agency comparison, interactive insights, a model-performance page and a gender demo | [`streamlit_app/README.md`](streamlit_app/README.md) |

## Cloud deployment (Azure)

The same images and manifests that run on minikube run on **Azure Kubernetes Service**. A Kustomize overlay (`kubernetes/overlays/azure/`) changes only what differs in the cloud: images from **Azure Container Registry**, a public **HTTPS ingress** with Let's Encrypt certificates, a ClusterIP instead of a NodePort for Streamlit, and API replicas spread across zones.

```bash
az login && bash scripts/azure/provision.sh      # resource group, ACR, AKS (+ Azure Monitor), Key Vault, Blob, ingress, cert-manager
export AZ_ACR_NAME=acrtravelml AZ_AKS_NAME=aks-travelml AZ_RESOURCE_GROUP=rg-travelml INGRESS_HOST=travel-ml.example.com
bash scripts/azure/deploy.sh                      # build → push to ACR → kubectl apply -k overlays/azure → smoke tests (rollback on failure)
```

**Testing towards cloud deployment** is layered: cloud-readiness manifest tests on every commit (`tests/test_cloud_manifests.py`), then on every deployment a container smoke test, a rollout check on AKS, an in-cluster smoke test, a public HTTPS smoke test and automatic rollback, plus a manual autoscaling check. Jenkins runs all of it with `TARGET=azure`. The manifests are standard Kubernetes, so AWS EKS or Google GKE need only a different registry and cluster login. Full guide: [`docs/cloud_deployment.md`](docs/cloud_deployment.md).

## Testing and quality

```bash
make test      # 48 tests: data validation, features, request schemas, recommender, model contracts, API endpoints, cloud manifests
make lint
```
* Quality gates (`scripts/quality_gate.py`) enforce absolute thresholds and block any model more than 5 % worse than the current champion.
* `scripts/smoke_test.py` checks a running container or cluster (local, AKS in-cluster or the public HTTPS host): readiness, each endpoint, and the 422 path.
* `scripts/drift_check.py` computes the PSI per feature for the last 90 days against the history.

## Further documentation
* [`docs/architecture.md`](docs/architecture.md): design decisions and the scaling path
* [`docs/cloud_deployment.md`](docs/cloud_deployment.md): Azure (AKS + ACR) deployment and cloud testing
* [`docs/model_report.md`](docs/model_report.md): full model evaluation and interpretation
* [`docs/project_report.md`](docs/project_report.md): final capstone report
* [`docs/video_script.md`](docs/video_script.md): timed script for the 15-minute video
* [`docs/interview_qa.md`](docs/interview_qa.md): answers to the follow-up interview questions
* [`CONTRIBUTING.md`](CONTRIBUTING.md): branching and commit-message conventions
