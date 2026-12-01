.PHONY: setup train api app test clean

PYTHON := venv/bin/python

# Create virtual environment and install deps
setup:
	python3 -m venv venv
	$(PYTHON) -m pip install --upgrade pip && $(PYTHON) -m pip install -r requirements.txt
	@echo "\n✅ Environment ready. Run 'make train' next."

# Train and save the model
train:
	cd src && ../$(PYTHON) train.py

# Run FastAPI server (dev mode with auto-reload)
api:
	cd src && ../$(PYTHON) -m uvicorn api:app --reload --host 0.0.0.0 --port 8000

# Run Streamlit dashboard
app:
	$(PYTHON) -m streamlit run app.py

# Quick smoke test — predict for a sample property
test:
	cd src && ../$(PYTHON) predict.py

# Remove generated artifacts
clean:
	rm -rf models/ venv/ __pycache__/ src/__pycache__/
	find . -name "*.pyc" -delete
	@echo "Cleaned up."
