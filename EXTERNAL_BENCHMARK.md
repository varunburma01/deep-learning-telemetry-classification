# Independent real-sensor benchmark

A separate binary classification experiment uses the UCI Occupancy Detection data (actual office temperature, humidity, light and CO2 measurements). The original four-class synthetic telemetry CNN is unchanged; this benchmark does not validate its labels or transferability.

## Reproduce

Install the repository requirements and run `python external_benchmark.py`. The script downloads the official archive, verifies expected files and numeric inputs, retains the supplied training and two test partitions, fits scaling only to training data, compares logistic regression with a majority baseline, checks for cross-split timestamp overlap, and writes `results/external_metrics.json`. Accuracy, balanced accuracy, macro F1 and confusion matrices are captured for each held-out partition. The GitHub Actions external benchmark retains the metrics artifact; only report measured values after a successful run.

## Attribution and limitations

Candanedo, L. (2016). Occupancy Detection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N. Licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Dataset documentation: https://archive.ics.uci.edu/dataset/357/occupancy-detection. Raw data is not redistributed in this repository. This is one office and one binary task, with temporal autocorrelation and possible deployment drift. No claim of manufacturing or edge deployment. See [development note](README.md#development-note); personal reproduction is pending.

## Verified results — January 1, 2027

[Successful GitHub Actions run](https://github.com/varunburma01/deep-learning-telemetry-classification/actions/runs/53168098657), with `external-sensor-metrics` artifact. 8,143 training rows; 2,665 and 9,752 held-out rows (20,560 total). Timestamp overlap check passed.

| Model and test split | Accuracy | Balanced accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Majority, test 1 | 63.53% | 50.00% | 0.3885 |
| Logistic regression, test 1 | 97.71% | 98.05% | 0.9755 |
| Majority, test 2 | 78.99% | 50.00% | 0.4413 |
| Logistic regression, test 2 | 98.51% | 97.39% | 0.9774 |

The first run exposed an unlabeled CSV row identifier. The parser was corrected to handle it explicitly, and the second run completed. Results establish performance on these source-provided splits only, not on the synthetic CNN or new buildings.
