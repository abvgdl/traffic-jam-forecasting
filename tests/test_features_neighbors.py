import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features_neighbors import (
    NEIGHBOR_FEATURES, add_neighbor_features, load_edges, neighbor_slots,
)


def graph_file(directory):
    edges = pd.DataFrame({
        "from": ["A", "C", "B", "A", "Z", "B", "B", "B"],
        "to": ["B", "B", "D", "A", "B", "A", "C", "C"],
        "cost": [100.0, 50.0, 10.0, 0.0, 5.0, 20.0, 30.0, 15.0],
    })
    path = Path(directory) / "distances.csv"
    edges.to_csv(path, index=False)
    return path


def speeds():
    index = pd.date_range("2012-03-05 00:00", periods=6, freq="5min")
    return pd.DataFrame({
        "A": [50, 51, 52, 53, 54, 55],
        "B": [60, 60, 60, 60, 60, 60],
        "C": [40, 41, 42, 43, 44, 45],
        "D": [30, 31, 32, 33, 34, 35],
    }, index=index, dtype="float32")


def table():
    stamps = speeds().index
    return pd.DataFrame({
        "sensor_id": pd.Categorical(["B", "A", "D", "B"]),
        "timestamp": [stamps[5], stamps[5], stamps[5], stamps[1]],
        "target": [1, 0, 1, 0],
        "split": pd.Categorical(["train"] * 4),
    })


class EdgeTests(unittest.TestCase):
    def test_cleaning_and_deduplication(self):
        with tempfile.TemporaryDirectory() as directory:
            edges = load_edges(graph_file(directory), ["A", "B", "C", "D"], verbose=False)
        pairs = list(zip(edges["from"], edges["to"]))
        self.assertNotIn(("A", "A"), pairs)          # self-loop
        self.assertNotIn(("Z", "B"), pairs)          # unknown sensor
        self.assertEqual(len(edges), len(edges.drop_duplicates(["from", "to"])))
        cost = edges.set_index(["from", "to"]).loc[("B", "C"), "cost"]
        self.assertEqual(cost, 15.0)                 # the cheaper of the duplicated edges

    def test_direction_and_k_nearest(self):
        with tempfile.TemporaryDirectory() as directory:
            edges = load_edges(graph_file(directory), ["A", "B", "C", "D"], verbose=False)
        ids = ["A", "B", "C", "D"]
        incoming, _, degree_in = neighbor_slots(edges, ids, "in", k=2)
        outgoing, _, degree_out = neighbor_slots(edges, ids, "out", k=2)
        # B is reached from C (50) and A (100); nearest first.
        self.assertEqual(list(incoming[1]), [2, 0])
        self.assertEqual(degree_in[1], 2)
        # B goes to D (10), A (20), C (15): k=2 keeps D and C, degree keeps 3.
        self.assertEqual(list(outgoing[1]), [3, 2])
        self.assertEqual(degree_out[1], 3)
        # D has no outgoing edges.
        self.assertEqual(list(outgoing[3]), [-1, -1])
        self.assertEqual(degree_out[3], 0)


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            cls.edges = load_edges(graph_file(directory), list(speeds().columns), verbose=False)
        cls.features = add_neighbor_features(table(), speeds(), cls.edges, k=2)

    def row(self, position):
        return self.features.iloc[position]

    def test_columns_and_rows_preserved(self):
        self.assertTrue(set(NEIGHBOR_FEATURES).issubset(self.features.columns))
        self.assertEqual(len(self.features), len(table()))
        self.assertEqual(list(self.features["sensor_id"]), list(table()["sensor_id"]))

    def test_incoming_aggregates(self):
        row = self.row(0)   # sensor B at 00:25, neighbours C=45 and A=55
        self.assertEqual(row["nbr_in_degree"], 2)
        self.assertEqual(row["nbr_in_known"], 2)
        self.assertAlmostEqual(row["nbr_in_speed_mean"], 50.0)
        self.assertAlmostEqual(row["nbr_in_speed_min"], 45.0)
        self.assertAlmostEqual(row["nbr_in_speed_nearest"], 45.0)   # C is closer
        self.assertAlmostEqual(row["nbr_in_delta10_mean"], 2.0)     # both rose by 2
        self.assertAlmostEqual(row["nbr_in_delta10_min"], 2.0)

    def test_outgoing_aggregates(self):
        row = self.row(0)   # nearest outgoing: D=35, then C=45 (A is third)
        self.assertEqual(row["nbr_out_degree"], 3)
        self.assertEqual(row["nbr_out_known"], 2)
        self.assertAlmostEqual(row["nbr_out_speed_mean"], 40.0)
        self.assertAlmostEqual(row["nbr_out_speed_min"], 35.0)
        self.assertAlmostEqual(row["nbr_out_speed_nearest"], 35.0)

    def test_sensor_without_outgoing_edges(self):
        row = self.row(2)   # sensor D
        self.assertEqual(row["nbr_out_degree"], 0)
        self.assertEqual(row["nbr_out_known"], 0)
        self.assertTrue(np.isnan(row["nbr_out_speed_mean"]))
        self.assertTrue(np.isnan(row["nbr_out_speed_nearest"]))

    def test_missing_neighbour_is_skipped(self):
        matrix = speeds().copy()
        matrix.loc[matrix.index[5], "C"] = np.nan     # closest incoming neighbour is down
        features = add_neighbor_features(table(), matrix, self.edges, k=2)
        row = features.iloc[0]
        self.assertEqual(row["nbr_in_known"], 1)
        self.assertAlmostEqual(row["nbr_in_speed_mean"], 55.0)
        self.assertTrue(np.isnan(row["nbr_in_speed_nearest"]))

    def test_zero_is_missing(self):
        matrix = speeds().copy()
        matrix.loc[matrix.index[5], "A"] = 0.0
        features = add_neighbor_features(table(), matrix, self.edges, k=2)
        self.assertEqual(features.iloc[0]["nbr_in_known"], 1)

    def test_no_history_before_the_first_reading(self):
        row = self.row(3)   # sensor B at 00:05, no t-10 reading
        self.assertEqual(row["nbr_in_known"], 2)
        self.assertTrue(np.isnan(row["nbr_in_delta10_mean"]))
        self.assertTrue(np.isnan(row["nbr_out_delta10_min"]))

    def test_features_do_not_see_the_future(self):
        changed = speeds().copy()
        changed.iloc[3:] = 20.0      # everything from 00:15 on
        other = add_neighbor_features(table(), changed, self.edges, k=2)
        past = table()["timestamp"] <= speeds().index[2]
        for column in NEIGHBOR_FEATURES:
            left = self.features.loc[past.to_numpy(), column].to_numpy()
            right = other.loc[past.to_numpy(), column].to_numpy()
            np.testing.assert_allclose(left, right, equal_nan=True)

    def test_k_is_respected(self):
        features = add_neighbor_features(table(), speeds(), self.edges, k=1)
        self.assertTrue((features["nbr_out_known"] <= 1).all())
        self.assertEqual(features.iloc[0]["nbr_out_degree"], 3)


if __name__ == "__main__":
    unittest.main()
