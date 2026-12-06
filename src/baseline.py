"""Reference logistic baseline for the local stage-2 experiment."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["sensor_id", "weekday"]
NUMERIC = [
    "time_sin", "time_cos", "weekend", "speed", "lag_5", "lag_10", "lag_15",
    "lag_30", "delta_10", "min_30", "mean_30",
]
FEATURES = CATEGORICAL + NUMERIC


def make_model(extra_features=()):
    preprocess = ColumnTransformer([
        ("calendar", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("flags", "passthrough", list(extra_features)),
    ], sparse_threshold=1.0)
    return make_pipeline(
        preprocess,
        LogisticRegression(solver="lbfgs", max_iter=400, C=1.0),
    )
