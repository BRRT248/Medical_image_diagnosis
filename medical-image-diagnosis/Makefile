
PY?=python

simulate:
	$(PY) -m src.data.simulate --n 2000 --out data/images

train:
	$(PY) -m src.models.cnn --data data/images --artifacts artifacts

figures:
	$(PY) -m src.analysis.plots --artifacts artifacts --outdir figures
