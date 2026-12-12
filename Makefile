PYTHON ?= python3

.PHONY: verify
verify:
	$(PYTHON) -m unittest discover -s tests
	$(PYTHON) -m activity.prepare
	$(PYTHON) -m activity.reproduce
	$(PYTHON) -m activity.policy
	$(PYTHON) -m activity.cascade
	$(PYTHON) tools/site_data.py
