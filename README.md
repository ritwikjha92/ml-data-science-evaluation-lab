# ML & Data Science Evaluation Lab

A reproducible ML evaluation project focused on leakage-safe model comparison, classification metrics, calibration, and error analysis. It generates a deterministic synthetic spectroscopy-style dataset so the workflow runs without external data.

## Run
```bash
pip install -e '.[dev]'
python -m mllab.run
pytest
```

The dataset is synthetic and should not be presented as a real industrial or clinical dataset.
