"""Build the shared stage-2 table from the original METR-LA HDF5.

One row is a pair "sensor x forecast time t". The row is kept when the road is
free at t (the last three speeds, including the current one, are known and
strictly above the threshold) and all six future five-minute speeds
t+5 ... t+30 are known.

Target: y = 1 if the six future speeds contain three consecutive readings
strictly below the threshold. The whole confirming run must fit into the
window, so the latest onset that can be counted is t+20 minutes.

Zeros in METR-LA are missing readings: the DCRNN authors mask them with
``null_val=0`` in the training loss and every metric
(``model/dcrnn_supervisor.py``, ``scripts/eval_baseline_methods.py``).
They become NaN before labelling and feature building.

Usage (from the repository root):

    python -m src.prepare_metr_la
    python -m src.prepare_metr_la --output data/processed/other.parquet --overwrite
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

THRESHOLD = 40.0            # mph
HORIZON = 6                 # future readings: t+5 ... t+30
RUN = 3                     # consecutive low readings that confirm a slowdown
STEP = pd.Timedelta(minutes=5)
SPLIT_FRACTIONS = (0.7, 0.1, 0.2)
SPLITS = ("train", "validation", "test")
LAGS = {"lag_5": 1, "lag_10": 2, "lag_15": 3, "lag_30": 6}
WINDOW_30 = 6               # readings t-25 ... t (the last half hour)
HOLIDAYS = pd.to_datetime(["2012-05-28"])   # Memorial Day, the only US federal holiday in the period
MIN_ROWS = 50_000

CALENDAR_FEATURES = ["sensor_id", "minute_of_day", "hour", "time_sin", "time_cos",
                     "weekday", "weekend", "holiday"]
LOCAL_FEATURES = ["speed", "lag_5", "lag_10", "lag_15", "lag_30", "delta_10",
                  "min_30", "mean_30", "missing_30"]
FEATURES = CALENDAR_FEATURES + LOCAL_FEATURES
# Not features: keys, the label (y is an alias of target kept for src/baseline.py),
# split and the onset time that is derived from the future window.
NON_FEATURES = ["timestamp", "target", "y", "split", "onset_min"]
COLUMNS = ["sensor_id", "timestamp", "target", "y", "split", "onset_min"] + \
    [c for c in FEATURES if c != "sensor_id"]


def load_speeds(path):
    """Read the HDF5 with h5py: the stored index carries a stale pickled freq
    that breaks pandas 2.x printing, so the frame is rebuilt from raw arrays."""
    with h5py.File(path, "r") as hdf:
        frame = hdf["df"]
        speeds = pd.DataFrame(
            frame["block0_values"][:].astype("float32"),
            index=pd.to_datetime(frame["axis1"][:], unit="ns"),
            columns=frame["block0_items"].asstr()[:],
        )
    speeds.index.name = "timestamp"
    speeds.columns.name = "sensor_id"
    return speeds


def check_raw(raw):
    """Fail loudly if the file is not the expected METR-LA grid."""
    expected = pd.date_range(raw.index[0], periods=len(raw), freq=STEP)
    if not raw.index.equals(expected):
        raise ValueError("Expected a continuous five-minute grid without duplicates")
    if raw.columns.duplicated().any():
        raise ValueError("Duplicate sensor columns")
    if (raw < 0).to_numpy().any():
        raise ValueError("Negative speeds")


def clean_speeds(raw):
    """Zero = missing reading (DCRNN convention)."""
    return raw.where(raw > 0)


def split_labels(index, fractions=SPLIT_FRACTIONS):
    """Chronological split of the time grid, the same for every sensor."""
    n = len(index)
    train_end = int(round(n * fractions[0]))
    validation_end = int(round(n * (fractions[0] + fractions[1])))
    return np.repeat(np.array(SPLITS), [train_end, validation_end - train_end, n - validation_end])


def label_future(speed, threshold=THRESHOLD, horizon=HORIZON, run=RUN):
    """Return (known, target, onset_steps) as arrays of shape (time, sensor)."""
    future = np.stack([speed.shift(-k).to_numpy() for k in range(1, horizon + 1)])
    known = ~np.isnan(future).any(axis=0)
    low = future < threshold                      # NaN compares as False
    onset = np.full(known.shape, np.nan, dtype="float32")
    target = np.zeros(known.shape, dtype=bool)
    for start in range(horizon - run, -1, -1):    # earliest start wins
        hit = np.logical_and.reduce(low[start:start + run])
        onset[hit] = start + 1                    # in five-minute steps after t
        target |= hit
    return known, target & known, onset


def build_table(raw, threshold=THRESHOLD, min_rows=MIN_ROWS):
    check_raw(raw)
    speed = clean_speeds(raw)
    values = speed.to_numpy()

    # Free road now: speeds at t, t-5, t-10 known and strictly above the threshold.
    free_now = np.logical_and.reduce([
        speed.shift(k).to_numpy() > threshold for k in range(RUN)
    ])
    known, target, onset = label_future(speed, threshold)

    split = split_labels(speed.index)
    # Drop t when t+30 falls into another split (or beyond the period end).
    same_split = np.r_[split[HORIZON:] == split[:-HORIZON], np.zeros(HORIZON, dtype=bool)]

    keep = free_now & known & same_split[:, None]
    time_row, sensor_col = np.nonzero(keep)
    times = speed.index.take(time_row)
    minute = (times.hour * 60 + times.minute).to_numpy()
    weekday = times.dayofweek.to_numpy()

    table = pd.DataFrame({
        "sensor_id": pd.Categorical(speed.columns.take(sensor_col),
                                    categories=list(speed.columns)),
        "timestamp": times,
        "target": target[time_row, sensor_col].astype("int8"),
        "split": pd.Categorical(split[time_row], categories=list(SPLITS), ordered=True),
        "onset_min": onset[time_row, sensor_col] * 5,
        "minute_of_day": minute.astype("int16"),
        "hour": (minute // 60).astype("int8"),
        "time_sin": np.sin(2 * np.pi * minute / 1440).astype("float32"),
        "time_cos": np.cos(2 * np.pi * minute / 1440).astype("float32"),
        "weekday": weekday.astype("int8"),
        "weekend": (weekday >= 5).astype("int8"),
        "holiday": times.normalize().isin(HOLIDAYS).astype("int8"),
        "speed": values[time_row, sensor_col],
    })
    table["y"] = table["target"]

    # History features use readings at t and earlier only.
    for name, lag in LAGS.items():
        table[name] = speed.shift(lag).to_numpy()[time_row, sensor_col]
    table["delta_10"] = table["speed"] - table["lag_10"]
    window = speed.rolling(WINDOW_30, min_periods=1)
    table["min_30"] = window.min().to_numpy()[time_row, sensor_col]
    table["mean_30"] = window.mean().to_numpy()[time_row, sensor_col]
    table["missing_30"] = (
        speed.isna().astype("int8").rolling(WINDOW_30, min_periods=1).sum()
        .to_numpy()[time_row, sensor_col].astype("int8")
    )
    # First rows of the series: the rolling window is shorter than 6 readings.
    head = time_row < WINDOW_30 - 1
    table.loc[head, "missing_30"] += (WINDOW_30 - 1 - time_row[head]).astype("int8")

    float_cols = ["speed", "lag_5", "lag_10", "lag_15", "lag_30", "delta_10",
                  "min_30", "mean_30", "onset_min"]
    table[float_cols] = table[float_cols].astype("float32")
    table = table[COLUMNS].sort_values(["timestamp", "sensor_id"], ignore_index=True)
    validate_table(table, min_rows)
    return table


def validate_table(table, min_rows=MIN_ROWS):
    if table.duplicated(["sensor_id", "timestamp"]).any():
        raise ValueError("Duplicate sensor x timestamp pairs")
    if len(table) < min_rows:
        raise ValueError(f"Only {len(table)} eligible rows, expected at least {min_rows}")
    if table[["sensor_id", "timestamp", "target", "split", "speed"]].isna().any().any():
        raise ValueError("Missing keys, target, split or current speed")
    if not table["target"].isin([0, 1]).all():
        raise ValueError("Target must be binary")
    ends = table.groupby("split", observed=True)["timestamp"].agg(["min", "max"])
    for first, second in zip(SPLITS, SPLITS[1:]):
        if ends.loc[first, "max"] + HORIZON * STEP >= ends.loc[second, "min"]:
            raise ValueError(f"Labelling window crosses the {first}/{second} boundary")


def split_summary(table, raw_index=None):
    """Dates and row counts per split."""
    summary = table.groupby("split", observed=True).agg(
        first=("timestamp", "min"), last=("timestamp", "max"),
        rows=("target", "size"), positives=("target", "sum"), share=("target", "mean"),
        sensors=("sensor_id", "nunique"),
    )
    if raw_index is not None:
        grid = pd.Series(split_labels(raw_index), index=raw_index)
        bounds = grid.groupby(grid).agg(lambda s: (s.index.min(), s.index.max()))
        summary["grid_from"] = [bounds[s][0] for s in summary.index]
        summary["grid_to"] = [bounds[s][1] for s in summary.index]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("data/metr-la.h5"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/metr_la.parquet"))
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing output file")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists; pass --overwrite or choose another path")
    raw = load_speeds(args.input)
    table = build_table(raw, threshold=args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.output, index=False)
    print(f"Saved {len(table):,} rows x {table.shape[1]} columns to {args.output}")
    print(split_summary(table, raw.index).to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
