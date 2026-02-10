PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
SHELL := /usr/bin/env bash

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

CONFIG ?= configs/smoke.yaml
DATASET ?= smoke

.PHONY: setup data train eval report all clean

setup:
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi
	bash scripts/bootstrap_venv.sh
	$(PIP) install --upgrade pip==24.0 wheel==0.43.0 setuptools==69.5.1
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

# DATASET=smoke (default): generate synthetic data fast.
# DATASET=librispeech: download + verify OpenSLR tarballs and build manifests.
data:
	$(PY) scripts/make_data.py --dataset $(DATASET)

train:
	$(PY) tools/run_suite.py --config $(CONFIG) --stage train --resume

eval:
	$(PY) tools/run_suite.py --config $(CONFIG) --stage eval --resume

report:
	$(PY) tools/make_report.py --runs runs --artifacts artifacts

all: setup data train eval report

clean:
	rm -rf $(VENV) runs artifacts reports
