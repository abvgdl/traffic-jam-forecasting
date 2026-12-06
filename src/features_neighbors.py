"""Neighbour features for the shared METR-LA table.

The road graph comes from the DCRNN distances file (`from`, `to`, `cost`).
Edges are directed as in the file: ``u -> v`` puts ``v`` into the outgoing
neighbourhood of ``u`` and ``u`` into the incoming neighbourhood of ``v``.
Self-loops and nodes missing from the HDF5 are dropped.

For every table row (sensor s at forecast time t) and every direction
(``in`` and ``out``) the script adds features built from the ``k`` nearest
neighbours of s in that direction:

* ``nbr_<dir>_degree``     number of graph neighbours in this direction;
* ``nbr_<dir>_known``      how many of the k nearest have a reading at t (at most k);
* ``nbr_<dir>_speed_mean`` mean speed at t over known nearest neighbours;
* ``nbr_<dir>_speed_min``  minimum speed at t over known nearest neighbours;
* ``nbr_<dir>_speed_nearest`` speed at t of the closest neighbour (missing if it has no reading);
* ``nbr_<dir>_delta10_mean`` mean change (t minus t-10) over neighbours known at both times;
* ``nbr_<dir>_delta10_min`` most negative change among those neighbours.

Only readings at t and earlier are used, so the features are available at
forecast time. A neighbour without a reading is skipped (zeros in METR-LA
are missing, see ``src/prepare_metr_la.py``). If no neighbour is known the
aggregates stay missing, as PROJECT.md requires.

Usage (from the repository root):

    python -m src.features_neighbors \
        --table data/processed/metr_la.parquet \
        --output data/processed/metr_la_neighbors.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.prepare_metr_la import FEATURES, STEP, clean_speeds, load_speeds

K = 5
DIRECTIONS = ("in", "out")
NEIGHBOR_FEATURES = [
    f"nbr_{direction}_{name}"
    for direction in DIRECTIONS
    for name in ("degree", "known", "speed_mean", "speed_min", "speed_nearest",
                 "delta10_mean", "delta10_min")
]
ALL_FEATURES = FEATURES + NEIGHBOR_FEATURES
NON_FEATURES = ["timestamp", "target", "y", "split", "onset_min"]


def load_edges(path, sensor_ids, verbose=True):
    """Read the directed distances file and keep the edges between known sensors."""
    edges = pd.read_csv(path, dtype={"from": str, "to": str})
    missing = {"from", "to", "cost"}.difference(edges.columns)
    if missing:
        raise ValueError(f"Distance file lacks columns: {sorted(missing)}")
    total = len(edges)
    edges = edges.loc[edges["from"].ne(edges["to"])]
    edges = edges.loc[edges["cost"].gt(0)]
    known = set(map(str, sensor_ids))
    edges = edges.loc[edges["from"].isin(known) & edges["to"].isin(known)]
    edges = edges.sort_values(["from", "to", "cost"]).drop_duplicates(["from", "to"])
    if verbose:
        print(f"Edges: {total} in file, {len(edges)} kept between {len(known)} sensors "
              f"(self-loops, zero costs and unknown sensors dropped)")
    return edges.reset_index(drop=True)


def neighbor_slots(edges, sensor_ids, direction, k=K):
    """Nearest ``k`` neighbours of every sensor in one direction.

    Returns ``(slots, distances, degree)``: ``slots`` holds column positions of
    the neighbours in ``sensor_ids`` padded with -1, ``distances`` the matching
    costs padded with NaN, ``degree`` the full neighbour count before the k cap.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    if k < 1:
        raise ValueError("k must be positive")
    key, other = ("to", "from") if direction == "in" else ("from", "to")
    position = {sensor: index for index, sensor in enumerate(sensor_ids)}
    slots = np.full((len(sensor_ids), k), -1, dtype="int32")
    distances = np.full((len(sensor_ids), k), np.nan, dtype="float32")
    degree = np.zeros(len(sensor_ids), dtype="int32")
    ordered = edges.sort_values("cost", kind="stable")
    for sensor, part in ordered.groupby(key, sort=False):
        row = position[sensor]
        degree[row] = len(part)
        head = part.head(k)
        slots[row, :len(head)] = [position[neighbour] for neighbour in head[other]]
        distances[row, :len(head)] = head["cost"].to_numpy()
    return slots, distances, degree


def add_neighbor_features(table, speeds, edges, k=K):
    """Return ``table`` with neighbour feature columns appended (same rows, same order)."""
    sensor_ids = [str(sensor) for sensor in speeds.columns]
    values = clean_speeds(speeds).to_numpy(dtype="float32")

    time_position = speeds.index.get_indexer(pd.DatetimeIndex(table["timestamp"]))
    if (time_position < 0).any():
        raise ValueError("Table contains timestamps absent from the speed matrix")
    sensor_position = pd.Index(sensor_ids).get_indexer(table["sensor_id"].astype(str))
    if (sensor_position < 0).any():
        raise ValueError("Table contains sensors absent from the speed matrix")
    lag_position = time_position - int(pd.Timedelta(minutes=10) / STEP)

    result = table.copy()
    for direction in DIRECTIONS:
        slots, _, degree = neighbor_slots(edges, sensor_ids, direction, k)
        row_slots = slots[sensor_position]          # (rows, k)
        rows = len(result)
        sum_now = np.zeros(rows, dtype="float64")
        cnt_now = np.zeros(rows, dtype="int32")
        min_now = np.full(rows, np.inf, dtype="float32")
        sum_delta = np.zeros(rows, dtype="float64")
        cnt_delta = np.zeros(rows, dtype="int32")
        min_delta = np.full(rows, np.inf, dtype="float32")
        nearest = np.full(rows, np.nan, dtype="float32")

        for slot in range(k):
            column = row_slots[:, slot]
            valid = column >= 0
            safe = np.where(valid, column, 0)
            now = values[time_position, safe].astype("float32")
            now[~valid] = np.nan
            before = values[np.clip(lag_position, 0, None), safe].astype("float32")
            before[~valid | (lag_position < 0)] = np.nan

            known = ~np.isnan(now)
            sum_now += np.where(known, now, 0.0)
            cnt_now += known
            np.minimum(min_now, np.where(known, now, np.inf), out=min_now)

            change = now - before
            both = known & ~np.isnan(before)
            sum_delta += np.where(both, change, 0.0)
            cnt_delta += both
            np.minimum(min_delta, np.where(both, change, np.inf), out=min_delta)

            if slot == 0:
                nearest = now.copy()

        prefix = f"nbr_{direction}_"
        result[prefix + "degree"] = degree[sensor_position].astype("int16")
        result[prefix + "known"] = cnt_now.astype("int16")
        result[prefix + "speed_mean"] = _divide(sum_now, cnt_now)
        result[prefix + "speed_min"] = _nan_where(min_now, cnt_now > 0)
        result[prefix + "speed_nearest"] = nearest
        result[prefix + "delta10_mean"] = _divide(sum_delta, cnt_delta)
        result[prefix + "delta10_min"] = _nan_where(min_delta, cnt_delta > 0)

    validate_features(result, k)
    return result


def _divide(total, count):
    out = np.full(len(total), np.nan, dtype="float64")
    np.divide(total, count, out=out, where=count > 0)
    return out.astype("float32")


def _nan_where(values, mask):
    out = values.copy()
    out[~mask] = np.nan
    return out.astype("float32")


def validate_features(table, k=K):
    """Fail loudly if the neighbour features break their contract."""
    if table.duplicated(["sensor_id", "timestamp"]).any():
        raise ValueError("Duplicate sensor x timestamp pairs")
    for direction in DIRECTIONS:
        prefix = f"nbr_{direction}_"
        degree = table[prefix + "degree"]
        known = table[prefix + "known"]
        if (known < 0).any() or (known > np.minimum(degree, k)).any():
            raise ValueError(f"{direction}: known neighbours outside [0, min(degree, k)]")
        if known.eq(0).any():
            empty = known.eq(0)
            for name in ("speed_mean", "speed_min", "speed_nearest", "delta10_mean", "delta10_min"):
                if table.loc[empty, prefix + name].notna().any():
                    raise ValueError(f"{direction}: aggregate present without known neighbours")
        if table[prefix + "speed_min"].notna().any():
            bad = table[prefix + "speed_min"] > table[prefix + "speed_mean"] + 1e-6
            if bad.any():
                raise ValueError(f"{direction}: min above mean")


def split_summary(table):
    return table.groupby("split", observed=True).agg(
        rows=("target", "size"),
        positives=("target", "sum"),
        nbr_in_known=("nbr_in_known", "mean"),
        nbr_out_known=("nbr_out_known", "mean"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, default=Path("data/processed/metr_la.parquet"))
    parser.add_argument("--speeds", type=Path, default=Path("data/metr-la.h5"))
    parser.add_argument("--distances", type=Path, default=Path("data/distances_la_2012.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/processed/metr_la_neighbors.parquet"))
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.table.is_file():
        parser.error(f"Table not found: {args.table}. Run python -m src.prepare_metr_la first")
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists; pass --overwrite or choose another path")

    table = pd.read_parquet(args.table)
    speeds = load_speeds(args.speeds)
    edges = load_edges(args.distances, list(speeds.columns))
    enriched = add_neighbor_features(table, speeds, edges, k=args.k)
    if len(enriched) != len(table) or not enriched["target"].equals(table["target"]):
        raise ValueError("Neighbour features changed the rows or the target")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(args.output, index=False)
    print(f"Saved {len(enriched):,} rows x {enriched.shape[1]} columns to {args.output}")
    print(split_summary(enriched).to_string(float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
