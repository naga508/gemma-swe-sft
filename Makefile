PY ?= python3

.PHONY: test test-fast notebook
test-fast:            ## self-tests + masking + end-to-end CLI (~10 s)
	$(PY) synth_trajectories.py --selftest
	$(PY) collect_trajectories.py --selftest
	DUMP=/tmp/one.jsonl $(PY) synth_trajectories.py --selftest > /dev/null
	$(PY) tests/test_mask.py /tmp/one.jsonl
	$(PY) tests/test_parse_patch.py
	$(PY) tests/e2e_cli.py
	$(PY) eval/trace_metrics.py --selftest
	$(PY) eval/export_rollouts.py --selftest

test: test-fast       ## + fuzz: random multi-site patches on real stdlib code (~40 s)
	$(PY) tests/fuzz_synth.py 300

notebook:             ## rebuild the Kaggle notebook from the tested sources
	$(PY) build_notebook.py
