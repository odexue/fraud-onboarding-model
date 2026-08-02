.PHONY: install data train promote serve reload-model test lint typecheck format \
	net up mlflow-up mlflow-start mlflow-stop mlflow-down mlflow-logs mlflow-status \
	app-up app-start app-stop app-down app-logs app-status clean

UV ?= uv
PORT ?= 8000
HOST ?= localhost
API_BEARER_TOKEN ?= change-me-in-production
MLFLOW_COMPOSE ?= docker compose -f docker-compose.mlflow.yml

install:
	$(UV) sync --all-extras

data:
	$(UV) run fraud-onboarding generate-data --rows 50000 --out data/raw/onboarding.parquet

train:
	$(UV) run fraud-onboarding train --data data/raw/onboarding.parquet

promote:
	$(UV) run fraud-onboarding promote --yes

serve:
	$(UV) run uvicorn fraud_onboarding.serving.app:app --host 0.0.0.0 --port $(PORT) --reload

reload-model:
	curl -fsS -X POST \
		-H "Authorization: Bearer $(API_BEARER_TOKEN)" \
		http://$(HOST):$(PORT)/reload-model

test:
	$(UV) run pytest -q --cov=fraud_onboarding --cov-report=term-missing

lint:
	$(UV) run ruff check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck:
	$(UV) run mypy src

# Shared network the two independent stacks join. Idempotent — safe to re-run.
net:
	docker network create fraud-net 2>/dev/null || true

# MLflow tracking server — its own Compose project, independent, long-lived.
mlflow-up: net
	$(MLFLOW_COMPOSE) up -d

mlflow-start:
	$(MLFLOW_COMPOSE) start

mlflow-stop:
	$(MLFLOW_COMPOSE) stop

# Removes the MLflow container. There is no volume, so this WIPES mlflow.db +
# artifacts. Use mlflow-stop/mlflow-start to preserve state.
mlflow-down:
	$(MLFLOW_COMPOSE) down

mlflow-logs:
	$(MLFLOW_COMPOSE) logs -f

mlflow-status:
	$(MLFLOW_COMPOSE) ps

# Serving app — its own Compose project, independent of MLflow.
app-up: net
	docker compose up -d

app-start:
	docker compose start

app-stop:
	docker compose stop

# Removes only the app container; MLflow is untouched.
app-down:
	docker compose down

app-logs:
	docker compose logs -f

app-status:
	docker compose ps

# Convenience: bring up the whole stack (MLflow first, then the app).
up: mlflow-up app-up

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +
