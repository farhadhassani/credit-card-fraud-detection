PYTHON ?= python

.PHONY: install train evaluate visualize notebook clean

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) src/train.py

evaluate:
	$(PYTHON) src/evaluate.py

visualize:
	$(PYTHON) src/visualize.py

notebook:
	jupyter nbconvert --to notebook --execute notebooks/fraud_detection_analysis.ipynb --output-dir notebooks --output fraud_detection_analysis.ipynb --ExecutePreprocessor.kernel_name=python3

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache .ipynb_checkpoints

