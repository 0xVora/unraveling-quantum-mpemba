# Reproducible build pipeline for:
# "Unraveling-Gauge Control and Ensemble-Trajectory Inversion of the Quantum Mpemba Effect"

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  CXX      ?= clang++
  CXXFLAGS := -O3 -std=c++20 -Wno-deprecated-declarations
  LDFLAGS  := -framework Accelerate
else
  CXX      ?= g++
  CXXFLAGS := -O3 -std=c++20 -pthread
  LDFLAGS  := -llapack -lblas
endif

.PHONY: all engine symbolic data figures paper arxiv test verify-bib clean

all: engine symbolic data figures verify-bib paper arxiv test

engine: bin/trajectory_engine

bin/trajectory_engine: src/cpp/trajectory_engine.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/cpp/trajectory_engine.cpp -o bin/trajectory_engine $(LDFLAGS)

symbolic:
	$(PYTHON) src/symbolic/gauge_invariance_and_fpt.py

data: engine
	$(PYTHON) scripts/run_experiments.py

figures:
	$(PYTHON) scripts/generate_figures.py

verify-bib:
	$(PYTHON) scripts/verify_bib.py paper/references.bib

paper:
	cd paper && tectonic -X compile main.tex --keep-intermediates --reruns 3

arxiv: paper
	$(PYTHON) scripts/build_arxiv_bundle.py
	rm -f paper/*.aux paper/*.blg paper/*.log paper/*.out

test: engine
	$(PYTEST) tests/ -v

clean:
	rm -rf bin/ paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out
