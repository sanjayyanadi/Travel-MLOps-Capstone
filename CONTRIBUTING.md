# Contributing

## Branching
* `main` is always deployable; Jenkins deploys from it.
* Feature branches are named `feat/<topic>`, `fix/<topic>` or `docs/<topic>`, and are merged through a pull request after CI passes.

## Commit messages – Conventional Commits
```
<type>(<scope>): <imperative summary>

feat(api): add batch scoring to /predict/flight-price
fix(recommender): exclude home city for cold-start users
```
Types: `feat`, `fix`, `refactor`, `test`, `docs`, `build` (Docker), `ci` (Jenkins), `deploy` (Kubernetes), `chore`.
Scopes: `data`, `features`, `regression`, `classification`, `recommender`, `tracking`, `api`, `streamlit`, `airflow`, `docker`, `k8s`, `jenkins`.

## Before pushing
```bash
make lint && make test
```
