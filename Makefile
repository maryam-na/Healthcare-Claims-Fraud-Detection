.PHONY: install pipeline dashboard check clean

PYTHON ?= python3
VENV_PYTHON = .venv/bin/python
VENV_PIP = .venv/bin/pip
STREAMLIT = .venv/bin/streamlit

install:
	$(PYTHON) -m venv .venv
	$(VENV_PIP) install -r requirements.txt

pipeline:
	$(VENV_PYTHON) backend/main.py

dashboard:
	$(STREAMLIT) run frontend/app.py

check:
	$(PYTHON) -m compileall backend frontend

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
