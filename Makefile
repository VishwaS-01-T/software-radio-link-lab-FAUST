PY := .venv/bin/python
# Faust for E10: defaults to an installed `faust`; pass paths for an uninstalled build.
FAUST ?= $(shell command -v faust)
FAUST_LIB ?=
FAUST_ARCH ?=

.PHONY: venv test test-all data results web analyser clean

# Create the virtual environment and install the package in editable mode.
venv:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e '.[dev,analyser]'

# Fast tests only (what CI runs).
test:
	$(PY) -m pytest -m "not slow" -q

# Everything, including slow Monte Carlo tests.
test-all:
	$(PY) -m pytest -q

# Generate the I/Q recordings in data/ (not committed: 6 MB, and quick to regenerate).
data:
	$(PY) experiments/make_recording.py

# Regenerate every plot and CSV in results/.
results: data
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
	$(PY) experiments/e09_analyser.py
	FAUST="$(FAUST)" FAUST_LIB="$(FAUST_LIB)" FAUST_ARCH="$(FAUST_ARCH)" $(PY) experiments/e10_faust.py
	$(PY) experiments/e11_link_study.py

# Build the browser front end into web/dist.
web:
	npm --prefix web install --no-fund --no-audit
	npm --prefix web run build

# Run the spectrum analyser at http://localhost:8000
analyser: data web
	.venv/bin/uvicorn analyzer.server:app --port 8000

clean:
	rm -rf .pytest_cache build *.egg-info web/dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
