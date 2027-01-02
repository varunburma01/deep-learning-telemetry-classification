# Deep Learning Telemetry Classification & Robustness

How well does a one-dimensional CNN recognize signal patterns when the input becomes noisy? This project compares clean and corrupted synthetic telemetry windows and includes a separate real-sensor classification benchmark.

## Run
Python 3.12; install a compatible CPU PyTorch distribution and the requirements. Previously recorded PyTorch: 2.16.0+cpu. Run `python train.py` and `python -m unittest -v test_signal`. Fresh results are saved to `results/metrics.json` and a local checkpoint. The checkpoint is not redistributed. The January 2027 GitHub Actions workflow reran CPU training and passed all five software tests, with 95.33% clean holdout accuracy. Recorded results derive from the full CNN source, not the smaller `legacy/telemetry.py` reconstruction. Five new tests for the independent sensor archive parser can be run with `python -m unittest -v test_external_benchmark`; they use generated fixtures.

## Experiment
Four balanced classes: normal, drift, transient spike, oscillation. 1,500 separately generated 96-point windows, 1,200 training and 300 holdout. Training-only normalization, fixed seeds, 1D CNN with convolution, ReLU, max pooling and Adam; 14 epochs. Clean holdout evaluated once; stress test adds Gaussian noise and masks 14 observations per window, imputing training mean.

| Condition | Accuracy | Macro F1 |
|---|---:|---:|
| Majority baseline | 25.0% | — |
| Clean | 95.3% (286/300) | 0.954 |
| Noise + masking | 79.0% (237/300) | 0.793 |

Accuracy dropped 16.3 percentage points under controlled corruption. Recorded 5/5 software tests cover shape, balance, independent windows, reproducibility and finite gradients. `recorded_metrics.json` contains both confusion matrices, seeds and loss; `recorded_tests.txt` and `recorded_training.txt` contain execution logs. `recorded_mlflow_receipt.json` preserves the earlier verified local tracking run. It does not prove current MLflow execution.

## Limitations
The four-class CNN experiment uses synthetic windows only. Investigating drift/spike confusion and testing additional seeds are sensible next steps. No clinical, customer or production performance is established.

## Independent sensor benchmark
A separate logistic regression experiment uses 20,560 real UCI office sensor observations. Held-out accuracy was 97.71% and 98.51% on two official test sets. See [the benchmark report](EXTERNAL_BENCHMARK.md) for baseline comparisons, attribution and limitations. These results do not validate the synthetic CNN.

## Engineering guide
See [engineering and reproduction guide](ENGINEERING.md) for CI, container usage, and release gates.

## Development note
The synthetic CNN and the separate UCI experiment were developed and evaluated with AI assistance. Personal reproduction and extension of the experiments are still review tasks.

Personal reproduction and extension tasks: [contribution record](https://github.com/varunburma01/portfolio-project-roadmap/blob/main/CONTRIBUTIONS.md#telemetry).
