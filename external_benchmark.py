"""Independent real-sensor benchmark, not validation of the synthetic CNN."""
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = 'https://archive.ics.uci.edu/static/public/357/occupancy%2Bdetection.zip'
FEATURES = ('Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio')
FILES = ('datatraining.txt', 'datatest.txt', 'datatest2.txt')

def load_archive(payload):
    splits = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in FILES:
            match = [n for n in archive.namelist() if Path(n).name == name]
            if len(match) != 1:
                raise ValueError(f'Missing or ambiguous {name}')
            with archive.open(match[0]) as data:
                reader = csv.reader(io.TextIOWrapper(data, encoding='utf-8-sig'))
                header = next(reader)
                rows = []
                for values in reader:
                    if len(values) == len(header) + 1 and values[0].isdigit():
                        values = values[1:]  # UCI files include an unlabeled row ID
                    if len(values) != len(header):
                        raise ValueError(f'Unexpected CSV width in {name}')
                    rows.append(dict(zip(header, values)))
            x = np.asarray([[float(row[f]) for f in FEATURES] for row in rows], dtype=float)
            y = np.asarray([int(row['Occupancy']) for row in rows], dtype=int)
            dates = {row['date'] for row in rows}
            if not len(rows) or not np.isfinite(x).all() or set(y) != {0, 1}:
                raise ValueError(f'Invalid sensor rows or labels in {name}')
            splits[name] = (x, y, dates)
    if any(splits[a][2] & splits[b][2] for i, a in enumerate(FILES) for b in FILES[i+1:]):
        raise ValueError('Source split timestamps overlap')
    return splits

def run(payload):
    splits = load_archive(payload)
    x, y, _ = splits[FILES[0]]
    models = {'majority': DummyClassifier(strategy='most_frequent'),
              'logistic_regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))}
    result = {'source': URL, 'dataset_doi': '10.24432/C5X01N', 'license': 'CC BY 4.0',
              'sha256': hashlib.sha256(payload).hexdigest(), 'features': list(FEATURES),
              'rows': {k: len(v[1]) for k, v in splits.items()}, 'test_results': {},
              'scope': 'Real office environmental sensor occupancy, binary model, separate from synthetic four-class CNN.'}
    for label, model in models.items():
        model.fit(x, y)
        scores = {}
        for name in FILES[1:]:
            xt, yt, _ = splits[name]
            pred = model.predict(xt)
            scores[name] = {'accuracy': float(accuracy_score(yt, pred)),
                            'balanced_accuracy': float(balanced_accuracy_score(yt, pred)),
                            'macro_f1': float(f1_score(yt, pred, average='macro', zero_division=0)),
                            'confusion_matrix': confusion_matrix(yt, pred, labels=[0, 1]).tolist()}
        result['test_results'][label] = scores
    return result

if __name__ == '__main__':
    with urllib.request.urlopen(URL, timeout=60) as response:
        payload = response.read(2_000_001)
    if len(payload) > 2_000_000:
        raise ValueError('Unexpectedly large source archive')
    report = run(payload)
    Path('results').mkdir(exist_ok=True)
    Path('results/external_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
