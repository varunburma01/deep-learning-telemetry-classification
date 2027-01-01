# Signal generation and evaluation

## Design

Independent seeded window sets → fit normalization on training only → CNN → clean and noisy/masked holdouts. The real sensor benchmark instead uses five environmental features and a scaled logistic regression with official timestamp-disjoint splits. These are different tasks; never transfer accuracy between them.

## Reproduce

Use Python 3.12. All examples use educational data; no credentials or real personal data are required.

```sh
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v test_signal
python train.py
```

## Container demo

```sh
docker build -t portfolio-demo .
docker run --rm portfolio-demo
```

## Evidence and boundaries

The archived CNN scores are 95.33% clean and 79.0% corrupted. Existing CI reproduces the two scores. The added archive tests exercise missing splits, timestamp overlap, nonfinite values and a tiny artificial end-to-end pipeline; they do not measure real-data generalization.

## Next validation

Compare multiple random seeds, per-class confusion and noise curves; preserve the test set for final evaluation.

See [CI runs](https://github.com/varunburma01/deep-learning-telemetry-classification/actions) for commit-specific test and container status.
