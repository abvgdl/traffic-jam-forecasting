import unittest

import numpy as np
import pandas as pd

from src.baseline import FEATURES, make_model, metrics_table, run_experiment


def make_table():
    times = pd.date_range("2026-01-01", periods=186, freq="5min")
    positions = list(range(0, 60)) + list(range(66, 120)) + list(range(126, 186))
    rows = []
    for pos in positions:
        for sensor in ("1", "2"):
            stamp = times[pos]
            speed = 50 + 8 * np.sin(pos / 10) + (sensor == "2") * 4
            rows.append({
                "timestamp": stamp,
                "sensor_id": sensor,
                "split": "train" if pos < 60 else "validation" if pos < 120 else "test",
                "y": int(pos % 9 == 0 or (sensor == "2" and pos % 11 == 0)),
                "time_sin": float(np.sin(2 * np.pi * (stamp.hour * 60 + stamp.minute) / 1440)),
                "time_cos": float(np.cos(2 * np.pi * (stamp.hour * 60 + stamp.minute) / 1440)),
                "weekday": int(stamp.dayofweek),
                "weekend": int(stamp.dayofweek >= 5),
                "speed": float(speed),
                "lag_5": float(speed - 1),
                "lag_10": float(speed - 2),
                "lag_15": float(speed - 3),
                "lag_30": float(speed - 6),
                "delta_10": 2.0,
                "min_30": float(speed - 6),
                "mean_30": float(speed - 3),
                "flag_if": int(pos % 14 == 0),
            })
    return pd.DataFrame(rows)


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = make_table()

    def test_base_run(self):
        result = run_experiment(self.table, c_values=(1.0,))
        self.assertEqual(result["features"], FEATURES)
        self.assertEqual(len(metrics_table(result)), 4)
        self.assertAlmostEqual(result["train"]["rows"], 120)
        self.assertGreaterEqual(result["logistic"]["validation"]["ap"], 0)
        self.assertLessEqual(result["logistic"]["test"]["ap"], 1)

    def test_additional_feature(self):
        result = run_experiment(self.table, extra_features=("flag_if",), c_values=(0.1,))
        self.assertIn("flag_if", result["features"])
        self.assertEqual(result["logistic"]["test"]["rows"], 120)
        self.assertTrue(hasattr(make_model(("flag_if",)), "predict_proba"))

    def test_rejects_missing_feature(self):
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            run_experiment(self.table, extra_features=("not_here",))

    def test_rejects_target_as_feature(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            make_model(("y",))

    def test_rejects_nonchronological_split(self):
        broken = self.table.copy()
        broken.loc[broken["split"].eq("train"), "timestamp"] += pd.Timedelta(hours=100)
        with self.assertRaisesRegex(ValueError, "chronological"):
            run_experiment(broken, c_values=(1.0,))


if __name__ == "__main__":
    unittest.main()
