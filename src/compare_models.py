import argparse
from itertools import product
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier, Pool
from threadpoolctl import threadpool_limits

from .baseline import (
    CALENDAR_NUMERIC,
    CATEGORICAL,
    FEATURES,
    CalendarBaseline,
    make_model,
    save_metrics,
    score_part,
    validate_table,
)


CALENDAR_FEATURES = CATEGORICAL + CALENDAR_NUMERIC
C_VALUES = (0.1, 1.0, 10.0)
CATBOOST_DEPTHS = (5, 7)
CATBOOST_RATES = (0.07, 0.15)
CATBOOST_ITERATIONS = (80, 160)
CATBOOST_SETTINGS = {
    "loss_function": "Logloss",
    "one_hot_max_size": 255,
    "border_count": 64,
    "l2_leaf_reg": 3.0,
    "random_seed": 42,
    "allow_writing_files": False,
    "verbose": False,
}


def record_trial(model, features, params, validation, probability, report):
    result = {
        "model": model,
        "features": features,
        "params": params,
        "validation": score_part(validation, probability),
    }
    report(f"{model} / {features} / {params}: AP {result['validation']['ap']:.6f}")
    return result


def search_logistic(train, validation, threads, report):
    pipeline = make_model(c=C_VALUES[0])
    preprocessing = pipeline[0]
    train_target = train["y"]
    train_features = preprocessing.fit_transform(train[FEATURES], train_target)
    validation_features = preprocessing.transform(validation[FEATURES])
    trials = []
    with threadpool_limits(limits=threads, user_api="blas"):
        for c in C_VALUES:
            model = make_model(c=c)[-1]
            model.fit(train_features, train_target)
            if model.n_iter_.max() >= model.max_iter:
                raise RuntimeError(f"Logistic regression did not converge for C={c}")
            trials.append(record_trial(
                "logistic", "calendar_local", {"C": c}, validation,
                model.predict_proba(validation_features)[:, 1], report,
            ))
    return trials


def catboost_pool(frame, features, threads):
    columns = frame[features].assign(
        sensor_id=frame["sensor_id"].astype(str),
        weekday=frame["weekday"].astype(str),
    )
    return Pool(columns, label=frame["y"], cat_features=CATEGORICAL, thread_count=threads)


def search_catboost(train, validation, threads, report, *, features=FEATURES, feature_name="calendar_local"):
    train_pool = catboost_pool(train, features, threads)
    validation_pool = catboost_pool(validation, features, threads)
    trials = []
    for depth, learning_rate in product(CATBOOST_DEPTHS, CATBOOST_RATES):
        params = {"depth": depth, "learning_rate": learning_rate}
        report(f"Fitting CatBoost on {feature_name}: {params}")
        model = CatBoostClassifier(
            **CATBOOST_SETTINGS, **params, iterations=max(CATBOOST_ITERATIONS), thread_count=threads,
        ).fit(train_pool)
        for iterations in CATBOOST_ITERATIONS:
            probability = model.predict_proba(
                validation_pool, ntree_end=iterations, thread_count=threads,
            )[:, 1]
            trials.append(record_trial(
                "catboost", feature_name, {**params, "iterations": iterations},
                validation, probability, report,
            ))
    return trials


def best_trial(trials):
    return max(trials, key=lambda trial: trial["validation"]["ap"])


def compare_models(table, threads=6, report=print):
    validate_table(table)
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
    catboost_trials = search_catboost(train, validation, threads, report)
    best_catboost = best_trial(catboost_trials)
    report("Fitting CatBoost on calendar features")
    calendar_model = CatBoostClassifier(
        **CATBOOST_SETTINGS, **best_catboost["params"], thread_count=threads,
    ).fit(catboost_pool(train, CALENDAR_FEATURES, threads))
    calendar_catboost = record_trial(
        "catboost", "calendar", best_catboost["params"], validation,
        calendar_model.predict_proba(
            catboost_pool(validation, CALENDAR_FEATURES, threads), thread_count=threads,
        )[:, 1],
        report,
    )
    comparison = [baseline, best_trial(logistic_trials), calendar_catboost, best_catboost]
    return {
        "train": {"rows": len(train), "positives": int(train["y"].sum())},
        "feature_sets": {
            "calendar_frequency": ["sensor_id", "weekday", "hour"],
            "calendar": CALENDAR_FEATURES,
            "calendar_local": FEATURES,
        },
        "catboost_settings": CATBOOST_SETTINGS,
        "trials": [baseline, *logistic_trials, *catboost_trials, calendar_catboost],
        "comparison": comparison,
        "selected": best_trial(comparison),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/metr_la.parquet"))
    parser.add_argument("--metrics", type=Path, default=Path("results/stage3_validation.json"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.data.is_file():
        parser.error(f"Shared table not found: {args.data}")
    table = pd.read_parquet(args.data, columns=FEATURES + ["timestamp", "y", "split"])
    results = compare_models(table, threads=args.threads)
    save_metrics(results, args.metrics)
    print(f"Saved: {args.metrics}")


if __name__ == "__main__":
    main()
