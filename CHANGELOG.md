# Changelog

## [1.1.0]
### Added
- Azure cloud deployment: Kustomize overlay for AKS with ACR images, HTTPS ingress (cert-manager), zone spreading and a ClusterIP Streamlit service.
- `scripts/azure/provision.sh` (ACR, AKS with Azure Monitor, Key Vault, Blob Storage, ingress-nginx, cert-manager) and `scripts/azure/deploy.sh`.
- Jenkins `TARGET=azure` path: push to ACR, deploy to AKS, in-cluster and public HTTPS smoke tests, rollback.
- Cloud-readiness tests (`tests/test_cloud_manifests.py`) and the guide `docs/cloud_deployment.md`.

## [1.0.0]
### Added
- Data loading, schema and relationship validation, and EDA.
- Flight price regression with feature selection, candidate comparison and unseen-route evaluation.
- Gender classifier with grouped nested cross-validation.
- Hybrid hotel recommender with temporal evaluation and weight tuning.
- MLflow tracking, registry and champion/challenger aliases.
- Flask REST API, Docker images, Docker Compose stack and Kubernetes manifests with HPA.
- Airflow DAGs for retraining, travel models and drift monitoring.
- Jenkins CI/CD pipeline with quality gate, smoke tests and automatic rollback.
- Streamlit app with recommendations, price estimator, insights and model performance.
