# Deep Learning Telemetry Classification and Model Evaluation

**Status:** New, AI-assisted reconstruction for review; not the original coursework or prior benchmark source. No historical metric is implied.

Synthetic 64-point signal windows for four operating conditions; 1,500 examples,
stratified 300-example holdout. Training normalization is learned only on training data.
A small PyTorch Conv1D model compares clean and noisy test inputs.

Run `pip install -r requirements.txt`, then `python telemetry.py`.
Use `python -m unittest test_telemetry.py` for data tests.
Use `python telemetry.py --mlflow` to log metrics locally after installing MLflow.
No hardware telemetry or prior metrics are represented. This environment lacks PyTorch,
so the end-to-end CNN training still needs execution; dataset tests are independently run.
