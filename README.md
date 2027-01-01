# Deep Learning Telemetry Classification & Robustness

Restored December 2026 AI-assisted, executed experiment source and historical results. Educational synthetic CPU experiment, not real equipment data or independently completed candidate work. Candidate reproduction is pending.

## Run
Python 3.12; install a compatible CPU PyTorch distribution and the requirements. Previously recorded PyTorch: 2.16.0+cpu. Run `python train.py` and `python -m unittest -v test_signal`. Fresh results are saved to `results/metrics.json` and a local checkpoint. The checkpoint is not redistributed. Current workspace has no PyTorch; fresh full training was not attempted here. Recorded results derive from the earlier source, not the smaller `telemetry.py` reconstruction (which remains in history and the repo).

## Experiment
Four balanced classes: normal, drift, transient spike, oscillation. 1,500 separately generated 96-point windows, 1,200 training and 300 holdout. Training-only normalization, fixed seeds, 1D CNN with convolution, ReLU, max pooling and Adam; 14 epochs. Clean holdout evaluated once; stress test adds Gaussian noise and masks 14 observations per window, imputing training mean.

| Condition | Accuracy | Macro F1 |
|---|---:|---:|
| Majority baseline | 25.0% | — |
| Clean | 95.3% (286/300) | 0.954 |
| Noise + masking | 79.0% (237/300) | 0.793 |

Accuracy dropped 16.3 percentage points under controlled corruption. Recorded 5/5 software tests cover shape, balance, independent windows, reproducibility and finite gradients. `recorded_metrics.json` contains both confusion matrices, seeds and loss; `recorded_tests.txt` and `recorded_training.txt` contain execution logs. `recorded_mlflow_receipt.json` preserves the earlier verified local tracking run. It does not prove current MLflow execution.

## Limitations
One controlled synthetic benchmark, no real telemetry, no clinical or customer use, no deployment. Reproduce with compatible CPU PyTorch, investigate drift/spike confusion and benchmark across new seeds before presenting personal results. Earlier results must not be inflated or assumed to generalize.

## Engineering guide
See [engineering and reproduction guide](ENGINEERING.md) for CI, container usage, and release gates.
