PYTHON ?= python3

.PHONY: verify
verify:
	$(PYTHON) -m unittest discover -s tests
	$(PYTHON) -m activity.prepare
	$(PYTHON) -m activity.model
	$(PYTHON) -m activity.policy
	$(PYTHON) -m activity.cascade
