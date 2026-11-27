PY ?= python

.PHONY: test testpack eval eval-part1 eval-part2 eval-part3 demo

test:
	$(PY) -m pytest -q

testpack:
	$(PY) testpack/build_synthetic.py

eval:
	$(PY) -m evals.run_all

eval-part1:
	$(PY) -m evals.part1

eval-part2:
	$(PY) -m evals.part2

eval-part3:
	$(PY) -m evals.part3

demo: testpack eval
	$(PY) -m uvicorn beatagent.server.app:app --port 8000
