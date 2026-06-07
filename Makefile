.PHONY: install data train promote serve reload-model test lint typecheck format \
	compose-up compose-start compose-stop compose-logs compose-status clean

UV ?= uv
PORT ?= 8000
HOST ?= localhost
API_BEARER_TOKEN ?= change-me-in-production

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

compose-up:
	docker compose up -d

compose-start:
	docker compose start

compose-stop:
	docker compose stop

compose-logs:
	docker compose logs -f

compose-status:
	docker compose ps

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +
