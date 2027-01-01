# Independent real-sensor benchmark

A separate binary classification experiment uses the UCI Occupancy Detection data (actual office temperature, humidity, light and CO2 measurements). The original four-class synthetic telemetry CNN is unchanged; this benchmark does not validate its labels or transferability.

## Reproduce

Install the repository requirements and run `python external_benchmark.py`. The script downloads the official archive, verifies expected files and numeric inputs, retains the supplied training and two test partitions, fits scaling only to training data, compares logistic regression with a majority baseline, checks for cross-split timestamp overlap, and writes `results/external_metrics.json`. Accuracy, balanced accuracy, macro F1 and confusion matrices are captured for each held-out partition. The GitHub Actions external benchmark retains the metrics artifact; only report measured values after a successful run.

## Attribution and limitations

Candanedo, L. (2016). Occupancy Detection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N. Licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Dataset documentation: https://archive.ics.uci.edu/dataset/357/occupancy-detection. Raw data is not redistributed in this repository. This is one office and one binary task, with temporal autocorrelation and possible deployment drift. No claim of manufacturing or edge deployment. AI-assisted experiment; candidate review is pending.
