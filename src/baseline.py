import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL = ["sensor_id", "weekday"]
CALENDAR_NUMERIC = ["time_sin", "time_cos", "weekend"]
LOCAL_NUMERIC = [
    "speed", "lag_5", "lag_10", "lag_15", "lag_30",
    "delta_10", "min_30", "mean_30",
]
FEATURES = CATEGORICAL + CALENDAR_NUMERIC + LOCAL_NUMERIC
SPLITS = ("train", "validation", "test")
NON_FEATURE_COLUMNS = {"y", "target", "onset_min", "split", "timestamp"}
ANOMALY_FLAGS = {"flag_mad", "flag_if"}


def make_model(extra_features=(), features=None, c=1.0):
    selected = list(FEATURES if features is None else features)
    selected += list(extra_features)
    selected = list(dict.fromkeys(selected))
    forbidden = sorted(NON_FEATURE_COLUMNS.intersection(selected))
    if forbidden:
        raise ValueError(f"Columns are reserved for labeling or splitting: {forbidden}")
    categorical = [column for column in CATEGORICAL if column in selected]
    flags = [column for column in selected if column in ANOMALY_FLAGS]
    numeric = [column for column in selected if column not in categorical and column not in ANOMALY_FLAGS]
    transforms = []
    if categorical:
        transforms.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    if numeric:
        transforms.append((
            "numeric",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            numeric,
        ))
    if flags:
        transforms.append(("flags", "passthrough", flags))
    if not transforms:
        raise ValueError("At least one feature is required")
    preprocessing = ColumnTransformer(transforms, sparse_threshold=1.0)
    return make_pipeline(
        preprocessing,
        LogisticRegression(solver="lbfgs", max_iter=400, C=c),
    )


def validate_table(table, extra_features=(), *, splits=SPLITS):
    required = set(FEATURES + ["timestamp", "split", "y"] + list(extra_features))
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Missing columns in the common table: {missing}")
    if table[list(required)].isna().any().loc[["timestamp", "split", "y", "sensor_id"]].any():
        raise ValueError("Missing timestamps, splits, targets or sensor IDs")
    if not table["y"].isin([0, 1]).all():
        raise ValueError("Target y must be binary")
    if set(table["split"].astype(str)) != set(splits):
        raise ValueError(f"Expected splits: {splits}")
    if table.duplicated(["timestamp", "sensor_id"]).any():
        raise ValueError("Duplicate sensor and timestamp pairs")
    starts = table.groupby("split", observed=True)["timestamp"].min()
    ends = table.groupby("split", observed=True)["timestamp"].max()
    for first, second in zip(splits, splits[1:]):
        if not ends[first] < starts[second]:
            raise ValueError("Splits are not chronological")
        if ends[first] + pd.Timedelta(minutes=30) >= starts[second]:
            raise ValueError("Forecast target horizon crosses a split boundary")


def _calendar_keys(frame):
    time = pd.to_datetime(frame["timestamp"])
    return pd.DataFrame({
        "sensor_id": frame["sensor_id"].astype(str).to_numpy(),
        "weekday": frame["weekday"].astype("int16").to_numpy(),
        "hour": time.dt.hour.to_numpy(),
    })


class CalendarBaseline:
    def __init__(self, smoothing=40.0):
        self.smoothing = float(smoothing)

    def fit(self, frame):
        keys = _calendar_keys(frame)
        keys["y"] = frame["y"].to_numpy()
        self.prior_ = float(keys["y"].mean())
        self.sensor_ = keys.groupby("sensor_id")["y"].agg(["sum", "count"])
        self.detailed_ = keys.groupby(["sensor_id", "weekday", "hour"])["y"].agg(["sum", "count"])
        return self

    def predict_proba(self, frame):
        keys = _calendar_keys(frame)
        sensor = keys[["sensor_id"]].merge(
            self.sensor_.reset_index(), on="sensor_id", how="left", sort=False
        )
        alpha = self.smoothing
        sensor_rate = (
            sensor["sum"].fillna(0).to_numpy() + alpha * self.prior_
        ) / (sensor["count"].fillna(0).to_numpy() + alpha)
        detail = keys.merge(
            self.detailed_.reset_index(), on=["sensor_id", "weekday", "hour"],
            how="left", sort=False
        )
        rate = (
            detail["sum"].fillna(0).to_numpy() + alpha * sensor_rate
        ) / (detail["count"].fillna(0).to_numpy() + alpha)
        return np.column_stack((1.0 - rate, rate))


def score_part(frame, probability):
    return {
        "rows": int(len(frame)),
        "positives": int(frame["y"].sum()),
        "prevalence": float(frame["y"].mean()),
        "ap": float(average_precision_score(frame["y"], probability)),
    }


def run_experiment(table, extra_features=(), c_values=(0.1, 1.0, 10.0)):
    table = table.copy()
    table["timestamp"] = pd.to_datetime(table["timestamp"])
    validate_table(table, extra_features)
    parts = {part: table.loc[table["split"].eq(part)] for part in SPLITS}
    train, validation, test = [parts[key] for key in SPLITS]
    if train["y"].nunique() != 2:
        raise ValueError("Both classes must occur in training data")
    if any(frame["y"].nunique() != 2 for frame in (validation, test)):
        raise ValueError("Validation and test must each contain both classes")

    calendar = CalendarBaseline().fit(train)
    calendar_results = {
        split: score_part(parts[split], calendar.predict_proba(parts[split])[:, 1])
        for split in ("validation", "test")
    }

    feature_columns = FEATURES + [column for column in extra_features if column not in FEATURES]
    search = []
    best_model = None
    best_ap = -np.inf
    best_c = None
    for c in c_values:
        if c <= 0:
            raise ValueError("C must be positive")
        model = make_model(extra_features, c=float(c))
        model.fit(train[feature_columns], train["y"])
        probabilities = model.predict_proba(validation[feature_columns])[:, 1]
        ap = float(average_precision_score(validation["y"], probabilities))
        search.append({"C": float(c), "validation_ap": ap})
        if ap > best_ap:
            best_ap, best_c, best_model = ap, float(c), model

    logistic_results = {
        "validation": score_part(
            validation, best_model.predict_proba(validation[feature_columns])[:, 1]
        ),
        "test": score_part(test, best_model.predict_proba(test[feature_columns])[:, 1]),
    }
    return {
        "data": "data/processed/metr_la.parquet",
        "target": "y",
        "split": "split",
        "features": feature_columns,
        "extra_features": list(extra_features),
        "train": {
            "rows": int(len(train)),
            "positives": int(train["y"].sum()),
            "prevalence": float(train["y"].mean()),
        },
        "calendar": calendar_results,
        "logistic": logistic_results,
        "selected_c": best_c,
        "validation_search": search,
        "validation_ap_gain": logistic_results["validation"]["ap"] - calendar_results["validation"]["ap"],
    }


def metrics_table(results):
    rows = []
    for model in ("calendar", "logistic"):
        for split in ("validation", "test"):
            rows.append({"model": model, "split": split, **results[model][split]})
    return pd.DataFrame(rows)


def save_metrics(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/metr_la.parquet"))
    parser.add_argument("--metrics", type=Path, default=Path("results/baseline_metrics.json"))
    parser.add_argument("--extra-features", nargs="*", default=[])
    parser.add_argument("--c-values", nargs="+", type=float, default=[0.1, 1.0, 10.0])
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Table not found: {args.data}. Run participant 1's preprocessing first")
    results = run_experiment(
        pd.read_parquet(args.data), extra_features=args.extra_features, c_values=args.c_values
    )
    results["data"] = str(args.data)
    save_metrics(results, args.metrics)
    print(metrics_table(results).to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Selected C: {results['selected_c']}")
    print(f"Saved: {args.metrics}")


if __name__ == "__main__":
    main()
