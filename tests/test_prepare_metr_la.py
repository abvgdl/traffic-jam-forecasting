import unittest

import numpy as np
import pandas as pd

from src.prepare_metr_la import (
    FEATURES, build_table, label_future, split_labels,
)


def frame(values, start="2012-03-05 08:00"):
    index = pd.date_range(start, periods=len(values), freq="5min")
    return pd.DataFrame({"s1": np.asarray(values, dtype="float32")}, index=index)


def label_at(values, t):
    speed = frame(values).where(lambda x: x > 0)
    known, target, onset = label_future(speed)
    return bool(known[t, 0]), bool(target[t, 0]), onset[t, 0]


class LabelTests(unittest.TestCase):
    def test_run_starting_at_t_plus_20_is_counted(self):
        #          t-2 t-1  t  +5  +10 +15 +20 +25 +30
        values = [60, 60, 60, 60, 60, 60, 30, 30, 30]
        self.assertEqual(label_at(values, 2), (True, True, 4.0))

    def test_run_starting_at_t_plus_25_is_not_counted(self):
        values = [60, 60, 60, 60, 60, 60, 60, 30, 30, 30]
        known, target, _ = label_at(values, 2)
        self.assertTrue(known)
        self.assertFalse(target)

    def test_two_low_readings_are_not_enough(self):
        values = [60, 60, 60, 30, 30, 60, 30, 30, 60]
        self.assertFalse(label_at(values, 2)[1])

    def test_threshold_is_strict(self):
        values = [60, 60, 60, 40, 40, 40, 60, 60, 60]
        self.assertFalse(label_at(values, 2)[1])

    def test_zero_in_window_makes_row_unknown(self):
        values = [60, 60, 60, 30, 0, 30, 30, 60, 60]
        self.assertFalse(label_at(values, 2)[0])

    def test_earliest_onset_is_reported(self):
        values = [60, 60, 60, 30, 30, 30, 30, 30, 30]
        self.assertEqual(label_at(values, 2)[2], 1.0)


class TableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        n = 2000
        base = 55 + 12 * np.sin(np.arange(n) / 40)
        values = np.column_stack([base + rng.normal(0, 3, n) for _ in range(30)])
        values[rng.random(values.shape) < 0.03] = 0.0
        index = pd.date_range("2012-03-01", periods=n, freq="5min")
        cls.raw = pd.DataFrame(values.astype("float32"), index=index,
                               columns=[str(i) for i in range(30)])
        cls.table = build_table(cls.raw, min_rows=1000)

    def test_columns_and_uniqueness(self):
        for column in ["sensor_id", "timestamp", "target", "split", *FEATURES]:
            self.assertIn(column, self.table.columns)
        self.assertFalse(self.table.duplicated(["sensor_id", "timestamp"]).any())
        self.assertTrue((self.table["target"] == self.table["y"]).all())

    def test_rows_are_free_now(self):
        self.assertTrue((self.table[["speed", "lag_5", "lag_10"]] > 40).all().all())

    def test_split_gaps_cover_label_window(self):
        bounds = self.table.groupby("split", observed=True)["timestamp"].agg(["min", "max"])
        gap = pd.Timedelta(minutes=30)
        self.assertLess(bounds.loc["train", "max"] + gap, bounds.loc["validation", "min"])
        self.assertLess(bounds.loc["validation", "max"] + gap, bounds.loc["test", "min"])

    def test_features_do_not_see_the_future(self):
        changed = self.raw.copy()
        cut = 1000
        changed.iloc[cut + 1:] = 65.0
        other = build_table(changed, min_rows=1000)
        moment = self.raw.index[cut]
        left = self.table[self.table["timestamp"] <= moment].set_index(["sensor_id", "timestamp"])
        right = other[other["timestamp"] <= moment].set_index(["sensor_id", "timestamp"])
        common = left.index.intersection(right.index)
        self.assertGreater(len(common), 100)
        pd.testing.assert_frame_equal(left.loc[common, FEATURES[1:]],
                                      right.loc[common, FEATURES[1:]])

    def test_split_proportions(self):
        labels = split_labels(self.raw.index)
        shares = pd.Series(labels).value_counts(normalize=True)
        self.assertAlmostEqual(shares["train"], 0.7, places=2)
        self.assertAlmostEqual(shares["validation"], 0.1, places=2)
        self.assertAlmostEqual(shares["test"], 0.2, places=2)


if __name__ == "__main__":
    unittest.main()
