# One command: `make demo` builds the test pack if missing, runs every eval (writes evals/RESULTS.md), then serves
# the UI at http://localhost:8000.  Quick UI only: `make app`.  Docker instead: `make docker`.
# Use a specific interpreter with e.g.  make PY=.venv/Scripts/python.exe demo   (Windows venv)  or  make PY=.venv/bin/python demo
# Chat turns use the LLM chain from .env (LLM_PROVIDERS, GEMINI_API_KEY ...); without a key the offline stand-in answers.
PY ?= python

.PHONY: help install test testpack eval eval-part1 eval-part2 eval-part3 app demo docker docker-eval

help:
	@echo "make install      install dependencies (CPU torch, requirements, basic-pitch, Chromium)"
	@echo "make demo         test pack (if missing) + all evals + UI on :8000"
	@echo "make app          UI only on :8000"
	@echo "make eval         all evals -> evals/RESULTS.md"
	@echo "make test         47 unit tests"
	@echo "make docker       docker compose up --build   (UI on :8000)"
	@echo "make docker-eval  docker compose run --rm --build evals"

install:
	$(PY) -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -e . -r requirements.txt
	$(PY) -m pip install --no-deps basic-pitch==0.4.0
	$(PY) -m playwright install chromium

test:
	$(PY) -m pytest -q

testpack:
	$(PY) testpack/build_synthetic.py

# run_all builds the test pack itself when testpack/audio is empty
eval:
	$(PY) -m evals.run_all

eval-part1:
	$(PY) -m evals.part1

eval-part2:
	$(PY) -m evals.part2

eval-part3:
	$(PY) -m evals.part3

app:
	$(PY) -m uvicorn beatagent.server.app:app --port 8000

demo: eval app

docker:
	docker compose up --build

docker-eval:
	docker compose run --rm --build evals
