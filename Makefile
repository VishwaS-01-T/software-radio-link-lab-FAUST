PY := .venv/bin/python

.PHONY: venv test test-all results clean

# Create the virtual environment and install the package in editable mode.
venv:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e '.[dev]'

# Fast tests only (what CI runs).
test:
	$(PY) -m pytest -m "not slow" -q

# Everything, including slow Monte Carlo tests.
test-all:
	$(PY) -m pytest -q

# Regenerate every plot and CSV in results/.
results:
	$(PY) experiments/e01_ber.py
	$(PY) experiments/e01_ber.py --sps 8
	$(PY) experiments/e01_constellation.py
	$(PY) experiments/e02_eye.py
	$(PY) experiments/e03_isi.py
	$(PY) experiments/e04_detection.py
	$(PY) experiments/e05_sync.py
	$(PY) experiments/e06_coding.py
	$(PY) experiments/e07_bursts.py
	$(PY) experiments/e08a_tone.py
	$(PY) experiments/e08b_hopping.py

clean:
	rm -rf .pytest_cache build *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
