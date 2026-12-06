"""Build a local stage-2 reference table from the original METR-LA HDF5."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 6)
STEP = pd.Timedelta(minutes=5)


def load_speeds(path):
    with h5py.File(path, "r") as hdf:
        frame = hdf["df"]
        speeds = pd.DataFrame(
            frame["block0_values"].astype("float32")[:],
            index=pd.to_datetime(frame["axis1"][:], unit="ns"),
            columns=frame["block0_items"].asstr()[:],
        ).sort_index()
    if not speeds.index.equals(pd.date_range(speeds.index[0], periods=len(speeds), freq=STEP)):
        raise ValueError("Expected a continuous five-minute time grid")
    return speeds


def time_split(index):
    train_end, validation_end = (int(len(index) * fraction) for fraction in (0.7, 0.8))
    return np.repeat(
        ["train", "validation", "test"],
        [train_end, validation_end - train_end, len(index) - validation_end],
    )


def build_table(raw):
    speed = raw.where(raw > 0)
    history = [speed.shift(lag) for lag in LAGS]
    future = [speed.shift(-offset) for offset in range(1, 7)]
    free_now = (speed > 40) & (history[0] > 40) & (history[1] > 40)
    known_future = np.logical_and.reduce([part.notna() for part in future])
    below = [part < 40 for part in future]
    target = np.logical_or.reduce([
        below[i] & below[i + 1] & below[i + 2] for i in range(4)
    ])
    split = time_split(raw.index)
    within_split = pd.Series(split).eq(pd.Series(split).shift(-6)).to_numpy()
    time_row, sensor_col = np.where(free_now.to_numpy() & known_future & within_split[:, None])
    times = raw.index.take(time_row)
    minute = times.hour * 60 + times.minute
    weekday = times.dayofweek
    table = pd.DataFrame({
        "timestamp": times,
        "sensor_id": pd.Categorical(raw.columns.take(sensor_col)),
        "split": pd.Categorical(split[time_row]),
        "y": target[time_row, sensor_col].astype("int8"),
        "time_sin": np.sin(2 * np.pi * minute / 1440).astype("float32"),
        "time_cos": np.cos(2 * np.pi * minute / 1440).astype("float32"),
        "weekday": weekday.astype("int8"),
        "weekend": (weekday >= 5).astype("int8"),
        "speed": speed.to_numpy()[time_row, sensor_col],
    })
    for lag, values in zip(LAGS, history):
        table[f"lag_{lag * 5}"] = values.to_numpy()[time_row, sensor_col]
    table["delta_10"] = table["speed"] - table["lag_10"]
    for label, values in {
        "min_30": speed.rolling(6, min_periods=1).min(),
        "mean_30": speed.rolling(6, min_periods=1).mean(),
    }.items():
        table[label] = values.to_numpy()[time_row, sensor_col].astype("float32")
    if len(table) < 50_000:
        raise ValueError("Expected at least 50,000 eligible forecasting rows")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/metr-la.h5"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/metr_la.parquet"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a fresh output path")
    table = build_table(load_speeds(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.output, index=False)
    print(table.groupby("split", observed=True)["y"].agg(["size", "mean"]))


if __name__ == "__main__":
    main()
