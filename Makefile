PYTHON ?= python3

.PHONY: verify
verify:
	$(PYTHON) -m activity.transfer
	$(PYTHON) -B product/validation/adaptation/test_adaptation.py
	$(PYTHON) -B product/validation/adaptation/experiment.py --check
	$(PYTHON) -B product/validation/adaptation/audit.py
	$(PYTHON) -B product/validation/adaptation/budget/test_budget.py
	$(PYTHON) -B product/validation/adaptation/budget/study.py --check
	$(PYTHON) -B product/validation/adaptation/budget/refit.py
	$(PYTHON) -m unittest discover -s tests
	$(PYTHON) -m activity.prepare
	$(PYTHON) -m activity.reproduce
	$(PYTHON) -m activity.policy
	$(PYTHON) -m activity.cascade
	$(PYTHON) tools/site_data.py
	$(PYTHON) -B -m activity.phone_pairs
	$(PYTHON) -B -m activity.phone_screen
	$(PYTHON) -B tools/phone_choices.py
	$(PYTHON) -B tools/phone_view.py
