# Fraud Onboarding Model

Production-ready training pipeline and inference service for detecting fraud during retail-bank customer onboarding.

- **Data:** Faker-driven synthetic onboarding generator with realistic fraud patterns (synthetic identity, velocity rings, ATO proxies, mule signals).
- **Model:** XGBoost as headline (with isotonic calibration), logistic regression as baseline.
- **Tracking:** MLflow tracking server (v3.10.1) runs as a Docker container, brought up via `docker compose`. UI/API exposed on `http://localhost:5555`, including the Model Registry.
- **Serving:** FastAPI with bearer-token auth, Prometheus metrics, structured JSON logs.
- **Packaging:** `uv` for env/deps; `src/` layout; ruff + mypy + pytest.

## Quickstart

### 1. Install

```bash
uv sync --all-extras
```

### 2. Bring up the stack (MLflow + serving app)

MLflow and the serving app run as **two independent Compose projects** that share
an external Docker network (`fraud-net`), so each has its own lifecycle — you can
rebuild or restart the app without touching the running MLflow server, and vice
versa. The MLflow tracking server runs as the official
`ghcr.io/mlflow/mlflow:v3.10.1` container; the FastAPI app reaches it over the
shared network at `http://mlflow:5000`.

```bash
make up            # bring up both stacks (creates fraud-net, then MLflow, then app)

# ...or manage each stack independently:
make mlflow-up     # MLflow only  (docker-compose.mlflow.yml)
make app-up        # app only     (docker-compose.yml)

make mlflow-stop   make app-stop     # halt without removing — state survives
make mlflow-start  make app-start    # resume after a stop
make mlflow-logs   make app-logs     # follow logs
make mlflow-status make app-status   # docker compose ps
```

Open the MLflow UI at <http://localhost:5555>.

> **State warning** — MLflow runs (`mlflow.db`) and artifacts live in the container's writable layer; there are no volumes backing this up. `make mlflow-stop` / `make mlflow-start` preserve state. **`make mlflow-down` (or `docker compose -f docker-compose.mlflow.yml down`) or rebuilding the MLflow image wipes all MLflow data.** Because the stacks are now independent, `make app-down` and app rebuilds no longer affect MLflow.

### 3. Generate synthetic onboarding data

```bash
make data
# uv run fraud-onboarding generate-data --rows 50000 --out data/raw/onboarding.parquet
```

### 4. Train a model

```bash
make train
# uv run fraud-onboarding train --data data/raw/onboarding.parquet
```

This will:
- Apply a temporal train/val/test split.
- Train a logistic-regression baseline and a calibrated XGBoost model.
- Log metrics, parameters, plots, and a model card to MLflow.
- Register the calibrated XGBoost model in the MLflow Model Registry as `fraud_onboarding` and tag it with the `@challenger` alias.

Promote `@challenger` to `@champion` (the alias the serving app loads) with:

```bash
uv run fraud-onboarding promote --yes
# or: make promote
```

This rotates the prior `@champion` to `@previous` and clears `@challenger`.

### 5. Serve

```bash
cp .env.example .env  # then edit API_BEARER_TOKEN
make serve
```

Test:

```bash
curl -X POST http://localhost:8000/score \
  -H "Authorization: Bearer <your token>" \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/sample_application.json
```

### 6. Run tests / lint / typecheck

```bash
make test
make lint
make typecheck
```

## Architecture

```
client ──► FastAPI /score ──► OnboardingApplication (pydantic)
                │                          │
                │                          ▼
                │                  feature pipeline (sklearn ColumnTransformer)
                │                          │
                │                          ▼
                │                  calibrated XGBoost classifier
                │                          │
                │                          ▼
                ▼                  risk_score (calibrated) ──► decision bands
   structured JSON logs + Prometheus metrics
```

Models are loaded from the MLflow registry at startup via `models:/<MODEL_NAME>@<MODEL_ALIAS>` (default alias: `champion`). Threshold tags (`review_threshold`, `reject_threshold`) travel with the version and are read at load time.

## Champion / challenger workflow

The registry uses **aliases** (not the deprecated stages) to manage rollout:

| Alias | Meaning |
|-------|---------|
| `@champion` | The version currently served by the app. |
| `@challenger` | The most recent training run, awaiting promotion. |
| `@previous` | The prior champion, kept for quick rollback. |

- Training sets `@challenger` automatically; it never auto-promotes.
- `fraud-onboarding promote [--version N] [--keep-challenger] [--yes]` moves `@champion` (and rotates the old champion to `@previous`). Without `--version`, the version currently carrying `@challenger` is promoted.
- Rolling back is just `fraud-onboarding promote --version <previous version> --yes`.

### Verifying a champion/challenger rollout end-to-end

These steps are run by a human against a live MLflow + app (not by automated tests):

1. `make up` — MLflow + app start (or `make mlflow-up && make app-up`); `/ready` returns 503 until a `@champion` exists.
2. `MLFLOW_TRACKING_URI=http://localhost:5555 uv run fraud-onboarding generate-data` then `... train`. Confirm in the MLflow UI that the new version carries the `@challenger` alias.
3. `uv run fraud-onboarding promote --yes`. Confirm `@champion` is now on the new version, the prior champion (if any) moved to `@previous`, and `@challenger` is cleared.
4. `docker compose restart app`; verify `/ready` returns 200 with `model_version` matching the promoted version and `/score` returns a decision.
5. **Negative path**: with only `@challenger` set, `/ready` stays 503 and the app logs `model_load_failed` — the intended safety property.
6. **Tag propagation**: confirm `/score` decision bands reflect the `review_threshold` / `reject_threshold` model-version tags set at training time, not the 0.3 / 0.7 fallback defaults.

### One-time migration from stages

If the local MLflow SQLite DB has versions sitting in `Staging`, set the `@champion` alias on the version you want served — either via the MLflow UI (Aliases column on the registered model page) or:

```bash
mlflow models set-alias --name fraud_onboarding --alias champion --version <N>
```

The old stage labels are ignored by the new loader.

## Decision bands

The training pipeline picks two thresholds from the validation set using a cost matrix
(`cost_fn`, `cost_fp_review`, `cost_fp_reject`):

- `score < review_threshold` → **approve**
- `review_threshold <= score < reject_threshold` → **review** (route to human analyst)
- `score >= reject_threshold` → **reject**

Override via `REVIEW_THRESHOLD` / `REJECT_THRESHOLD` env vars.

## Leaving human feedback in the MLflow UI

Every scoring request is emitted as an **MLflow trace** in the `fraud_onboarding`
experiment. A fraud analyst reviewing a flagged application opens that trace in the
MLflow UI and records their verdict as a **feedback assessment** — human ground-truth
we can later measure the model against. No REST endpoint is involved; feedback is
entered in the UI.

Tracing is on by default (`TRACING_ENABLED=true`); set `TRACING_ENABLED=false` to
turn it off. Scoring never blocks on the tracking server — if MLflow is unreachable,
the response still returns with `trace_id: null`.

**Prerequisites:** MLflow and the app are running (`make mlflow-up && make serve`),
and the MLflow UI is reachable at <http://localhost:5555> (host port from
`docker-compose.mlflow.yml`; it maps to the value of `MLFLOW_TRACKING_URI`).

### Step 1 — score an application and grab its `trace_id`

```bash
curl -X POST http://localhost:8000/score \
  -H "Authorization: Bearer <your token>" \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/sample_application.json
```

The JSON response now includes a `trace_id`:

```json
{
  "application_id": "app-123",
  "risk_score": 0.82,
  "decision": "reject",
  "model_name": "fraud_onboarding",
  "model_version": "3",
  "trace_id": "tr-8fdbf409a92e3e8bc44a86e3bfd2e87c"
}
```

### Step 2 — open the trace

In the MLflow UI (<http://localhost:5555>), select the **`fraud_onboarding`**
experiment and open the **Traces** tab. Find the row by pasting the `trace_id`,
or filter on a trace tag in the search box, e.g.:

```
tags.decision = 'reject'
tags.application_id_hash = '<hash from the logs>'
```

Click the trace to open its detail view.

### Step 3 — read the context

The `score` span shows the inputs (`application_id_hash` — the **hashed** id, never
raw PII) and outputs (`risk_score`, `decision`). The trace tags carry `decision`,
`model_name`, `model_version`, `application_id_hash`, and `risk_score` so you know
exactly what the model saw and decided.

### Step 4 — add your feedback

In the trace detail's **Assessments** panel, add a feedback assessment:

| Field | Value |
| --- | --- |
| **Name** | `analyst_verdict` |
| **Value** | `confirmed_fraud`, `legitimate`, or `inconclusive` |
| **Rationale** | free text, e.g. *"synthetic identity; device seen on 12 prior apps"* |

The source is recorded as **Human**. Save — the assessment now appears on the trace.

### Step 5 — use it

Feedback assessments are queryable with the client API, so analyst verdicts become
an eval set for tracking model quality over time:

```python
import mlflow
traces = mlflow.search_traces(
    experiment_names=["fraud_onboarding"],
    filter_string="tags.decision = 'reject'",
)
# each trace's `.info.assessments` holds the analyst_verdict feedback
```

> If a `/score` response has `trace_id: null`, tracing is disabled
> (`TRACING_ENABLED=false`) or the tracking server was unreachable when the request
> was scored — the application won't appear in the Traces tab.

## Layout

```
src/fraud_onboarding/
  config.py            # pydantic-settings
  schema.py            # OnboardingApplication, ScoreRequest, ScoreResponse
  data/                # synthetic generator + temporal split
  features/            # derived features + ColumnTransformer
  models/              # baseline LR, XGBoost
  training/            # train.py, evaluate.py, threshold.py
  serving/             # FastAPI app, MLflow loader, auth, tracing
  cli.py               # `fraud-onboarding` typer CLI
tests/                 # pytest suite
Dockerfile
pyproject.toml
```

## Docker

The stack is split across **two Compose projects** at the repo root so their
lifecycles are independent:

- `docker-compose.mlflow.yml` — the MLflow tracking server (project `fraud-mlflow`).
- `docker-compose.yml` — the FastAPI app (project `fraud-app`).

They join a shared external Docker network, `fraud-net`, which the `make` targets
create idempotently.

```bash
make mlflow-up       # start MLflow (long-lived); leave it running
make app-up          # build the app image (first time) and start the app
make app-down        # remove the app container — MLflow keeps running
make mlflow-stop     # halt MLflow; state preserved (make mlflow-start to resume)
```

How the two containers find each other:

- Both services attach to the external `fraud-net` network. Even though they live in separate Compose projects, Compose registers each service's name as a network alias, so the `app` container still reaches MLflow via Docker DNS at `http://mlflow:5000` — `mlflow` is the compose service name, `5000` is the container-internal port.
- Host port **5555** maps to container port **5000** (`"5555:5000"` in `docker-compose.mlflow.yml`), so you can hit `http://localhost:5555` from your browser or from `make train` on the host.
- The MLflow image is `ghcr.io/mlflow/mlflow:v3.10.1`; the Python client is pinned to `mlflow>=3.10,<3.11` in `pyproject.toml` so the client and server speak the same protocol version.

### Verify the MLflow server

After upgrading the image or first bringing up the stack, confirm the server is healthy and reachable:

```bash
docker compose -f docker-compose.mlflow.yml pull   # fetch the pinned v3.10.1 image
make mlflow-up                                      # or `make mlflow-start` if already created
make mlflow-status                                  # mlflow service should report `healthy`
curl -sf http://localhost:5555/health              # manual health check from the host
```

Then open <http://localhost:5555> in a browser — the MLflow UI should load. Optionally run `make train` end-to-end to confirm the client (`mlflow>=3.10,<3.11`) and the server speak the same protocol and a run + registered model appear in the UI.

## Production notes

- **Auth:** rotate `API_BEARER_TOKEN` and front the service with mTLS or an API gateway.
- **PII:** the structured logger only logs the *hashed* `application_id`, model version, latency, and decision — never the raw payload.
- **Calibration:** the headline model is isotonic-calibrated against the validation fold so `risk_score` is a probability you can threshold or layer with rules.
- **Fairness:** training logs a fairness slice report across `channel` and `state` — review before promoting any `@challenger` to `@champion`.
