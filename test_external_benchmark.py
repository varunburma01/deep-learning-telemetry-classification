import io
import unittest
import zipfile
from external_benchmark import FILES, load_archive, run

def archive_fixture(overlap=False, bad_value=False, omit=False):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for i, name in enumerate(FILES):
            if omit and i == 2:
                continue
            day = 0 if overlap else i
            header = "date,Temperature,Humidity,Light,CO2,HumidityRatio,Occupancy\n"
            rows = []
            for j in range(8):
                label = j % 2
                temp = "nan" if bad_value and j == 0 else str(20 + label)
                rows.append(f"d{day}-{j},{temp},30,{500*label},{400+100*label},0.004,{label}")
            z.writestr(name, header + "\n".join(rows))
    return data.getvalue()

class ExternalBenchmarkTests(unittest.TestCase):
    def test_disjoint_splits(self):
        splits = load_archive(archive_fixture())
        self.assertEqual([len(splits[f][1]) for f in FILES], [8, 8, 8])
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError): load_archive(archive_fixture(overlap=True))
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError): load_archive(archive_fixture(bad_value=True))
    def test_missing_split_rejected(self):
        with self.assertRaises(ValueError): load_archive(archive_fixture(omit=True))
    def test_end_to_end(self):
        result = run(archive_fixture())
        self.assertEqual(result["test_results"]["logistic_regression"][FILES[1]]["accuracy"], 1.0)
        self.assertEqual(result["test_results"]["majority"][FILES[1]]["accuracy"], 0.5)
