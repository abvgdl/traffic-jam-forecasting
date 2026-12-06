"""Compare neighbor groups on the shared train and validation rows."""

import pandas as pd
from catboost import CatBoostClassifier

from .baseline import FEATURES, CalendarBaseline, validate_table
from .compare_models import (
    CATBOOST_SETTINGS,
    best_trial,
    catboost_pool,
    record_trial,
    search_catboost,
    search_logistic,
)
from .features_neighbors import NEIGHBOR_FEATURES, add_neighbor_features, load_edges
from .prepare_metr_la import check_raw, load_speeds

KEYS = ["sensor_id", "timestamp"]
FIXED_PARAMS = {"depth": 7, "learning_rate": 0.15, "iterations": 160}
FEATURE_SETS = {
    "calendar_local": FEATURES,
    "incoming": FEATURES + [name for name in NEIGHBOR_FEATURES if name.startswith("nbr_in_")],
    "outgoing": FEATURES + [name for name in NEIGHBOR_FEATURES if name.startswith("nbr_out_")],
    "both": FEATURES + NEIGHBOR_FEATURES,
}


def load_experiment_rows(table_path, speed_path, distances_path):
    columns = FEATURES + ["timestamp", "y", "split"]
    rows = pd.read_parquet(
        table_path, columns=columns, filters=[("split", "in", ["train", "validation"])],
    )
    speeds = load_speeds(speed_path)
    check_raw(speeds)
    edges = load_edges(distances_path, speeds.columns)
    enriched = add_neighbor_features(rows, speeds, edges)
    pd.testing.assert_frame_equal(enriched[KEYS + ["y", "split"]], rows[KEYS + ["y", "split"]])

    # At both split ends, verify that removing all later measurements has no effect.
    for split in ("train", "validation"):
        part = rows.loc[rows["split"].eq(split)]
        cutoff = part["timestamp"].max()
        snapshot = part.loc[part["timestamp"].eq(cutoff)]
        truncated = add_neighbor_features(snapshot, speeds.loc[:cutoff], edges)
        pd.testing.assert_frame_equal(
            enriched.loc[snapshot.index, NEIGHBOR_FEATURES], truncated[NEIGHBOR_FEATURES],
        )
    return enriched


def compare_feature_sets(table, threads=6, report=print):
    validate_table(table, NEIGHBOR_FEATURES, splits=("train", "validation"))
    train = table.loc[table["split"].eq("train")]
    validation = table.loc[table["split"].eq("validation")]
    if train["y"].nunique() != 2 or validation["y"].nunique() != 2:
        raise ValueError("Train and validation must each contain both classes")

    calendar = CalendarBaseline().fit(train)
    baseline = record_trial(
        "calendar", "calendar_frequency", {"smoothing": calendar.smoothing}, validation,
        calendar.predict_proba(validation)[:, 1], report,
    )
    logistic_trials = search_logistic(train, validation, threads, report)
    catboost_trials = []
    for name, features in FEATURE_SETS.items():
        report(f"Fitting fixed CatBoost on {name}")
        model = CatBoostClassifier(
            **CATBOOST_SETTINGS, **FIXED_PARAMS, thread_count=threads,
        ).fit(catboost_pool(train, features, threads))
        probability = model.predict_proba(
            catboost_pool(validation, features, threads), thread_count=threads,
        )[:, 1]
        catboost_trials.append(record_trial(
            "catboost", name, FIXED_PARAMS, validation, probability, report,
        ))
    return [baseline, best_trial(logistic_trials), *catboost_trials], best_trial(catboost_trials)
