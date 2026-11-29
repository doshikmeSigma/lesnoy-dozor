PYTHON ?= python3

.PHONY: api web build test

api:
	cd backend && $(PYTHON) -m uvicorn app.main:app --reload --port 8000

web:
	cd frontend && npm run dev

build:
	cd frontend && npm run build

test:
	cd backend && $(PYTHON) -m pytest -q
	cd frontend && npm run build
