from __future__ import annotations

import math
from numbers import Number
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_DIR, MODELS_DIR
from .utils import write_json

NON_FEATURE_COLUMNS = {
    "article_id",
    "ticker",
    "company",
    "source",
    "headline",
    "body",
    "published_at_utc",
    "aligned_session",
    "entities",
    "ner_model",
    "embedding_model",
    "entry_session",
    "exit_session",
    "entry_price",
    "exit_price",
    "horizon_days",
    "benchmark_entry_price",
    "benchmark_exit_price",
    "stock_return",
    "benchmark_return",
    "abnormal_return",
    "post_news_volatility",
    "direction_label",
    "large_move_label",
    "split",
    "model_scope",
    "event_model_used",
    "event_trade_allowed",
    "large_move_model_used",
    "predicted_abnormal_return",
    "predicted_post_news_volatility",
    "predicted_large_move_probability",
    "predicted_positive_abnormal_probability",
    "calibrated_positive_probability",
    "predicted_direction",
    "calibrated_direction",
    "confidence_score",
    "position_score",
    "suggested_trade_sign",
    "all_strategy_net_abnormal_return",
    "strategy_net_abnormal_return",
}

DEFAULT_HORIZON_DAYS = 1
DEFAULT_TEST_FRACTION = 0.2
DEFAULT_TRANSACTION_COST_BPS = 10.0
MIN_LARGE_DATASET_ROWS = 15
PREFERRED_MIN_TRAIN_ROWS = 10
PREFERRED_MIN_TEST_ROWS = 5
LONG_SPAN_DAYS = 30.0
PREFERRED_TEST_WINDOW_DAYS = 7.0
SUPPORTED_EVENT_TYPES = {
    "earnings",
    "analyst_rating",
    "guidance",
    "mna",
    "product_news",
    "regulation",
    "litigation",
}
EPSILON = 1e-6


def train_models(
    features_path: Path | None = None,
    labels_path: Path | None = None,
    target: str = "both",
    split_date: str | None = None,
    validation_mode: str = "walk_forward",
    n_splits: int = 5,
    embargo_days: int | None = None,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    model_family: str = "hist_gradient_boosting",
    event_modeling: str = "event_specific",
    min_event_train_rows: int = 75,
    large_move_quantile: float = 0.75,
    calibration_method: str = "sigmoid",
    calibration_fraction: float = 0.2,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    predictions_path: Path | None = None,
    metrics_path: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    try:
        import joblib
        import pandas as pd
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
        )
        from sklearn.impute import SimpleImputer
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            brier_score_loss,
            f1_score,
            log_loss,
            mean_absolute_error,
            mean_squared_error,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError("Install pandas, scikit-learn, and joblib to train models.") from exc

    if target not in {"return", "volatility", "both"}:
        raise ValueError("target must be one of: return, volatility, both")
    if validation_mode not in {"single_holdout", "walk_forward"}:
        raise ValueError("validation_mode must be one of: single_holdout, walk_forward")
    if event_modeling not in {"event_specific", "pooled"}:
        raise ValueError("event_modeling must be one of: event_specific, pooled")
    if model_family not in {"hist_gradient_boosting", "random_forest", "logistic"}:
        raise ValueError("model_family must be one of: hist_gradient_boosting, random_forest, logistic")
    if calibration_method not in {"sigmoid", "isotonic"}:
        raise ValueError("calibration_method must be one of: sigmoid, isotonic")
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    if min_event_train_rows < 1:
        raise ValueError("min_event_train_rows must be >= 1")
    if not 0.0 < large_move_quantile < 1.0:
        raise ValueError("large_move_quantile must be between 0 and 1")
    if not 0.0 <= calibration_fraction < 0.5:
        raise ValueError("calibration_fraction must be >= 0 and < 0.5")
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps must be >= 0")
    if embargo_days is None:
        embargo_days = horizon_days
    if embargo_days < 0:
        raise ValueError("embargo_days must be >= 0")

    sklearn = {
        "Pipeline": Pipeline,
        "SimpleImputer": SimpleImputer,
        "StandardScaler": StandardScaler,
        "LogisticRegression": LogisticRegression,
        "IsotonicRegression": IsotonicRegression,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
        "RandomForestClassifier": RandomForestClassifier,
        "RandomForestRegressor": RandomForestRegressor,
        "accuracy_score": accuracy_score,
        "brier_score_loss": brier_score_loss,
        "f1_score": f1_score,
        "log_loss": log_loss,
        "mean_absolute_error": mean_absolute_error,
        "mean_squared_error": mean_squared_error,
        "precision_score": precision_score,
        "recall_score": recall_score,
        "roc_auc_score": roc_auc_score,
    }

    features_path = features_path or (ARTIFACTS_DIR / "features.parquet")
    labels_path = labels_path or (ARTIFACTS_DIR / "labels.parquet")
    predictions_path = predictions_path or (ARTIFACTS_DIR / "predictions.parquet")
    metrics_path = metrics_path or (ARTIFACTS_DIR / "metrics.json")
    models_dir = models_dir or MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(features_path)
    labels = _filter_labels_for_horizon(pd.read_parquet(labels_path), horizon_days)
    data = features.merge(labels, on=["article_id", "ticker"], how="inner")
    if data.empty:
        raise RuntimeError(
            "No joined feature/label rows are available for training. "
            "Rebuild features and labels for the same article set and horizon."
        )

    data["published_at_utc"] = pd.to_datetime(data["published_at_utc"], utc=True)
    data = data.sort_values(["published_at_utc", "article_id", "ticker"]).reset_index(drop=True)
    if "event_type" not in data.columns:
        data["event_type"] = data["topic"] if "topic" in data.columns else "general"
    data["event_type"] = data["event_type"].fillna("general").astype(str)
    if "topic" not in data.columns:
        data["topic"] = data["event_type"]
    if "time_of_day" not in data.columns:
        data["time_of_day"] = "unknown"
    data["direction_label"] = (data["abnormal_return"] > 0).astype(int)

    if split_date is None:
        split_timestamp, split_metadata = select_automatic_split(data["published_at_utc"])
    else:
        split_timestamp = _coerce_utc_timestamp(split_date)
        split_metadata = describe_time_split(data["published_at_utc"], split_timestamp, mode="manual")
    data["split"] = ["train" if value < split_timestamp else "test" for value in data["published_at_utc"]]
    if (data["split"] == "test").sum() == 0 or (data["split"] == "train").sum() == 0:
        raise RuntimeError("Time split produced an empty train or test set. Choose a different split date.")

    X = _make_feature_matrix(data)
    train_index = data.index[data["split"] == "train"]
    test_index = data.index[data["split"] == "test"]

    common_config = {
        "target": target,
        "model_family": model_family,
        "event_modeling": event_modeling,
        "min_event_train_rows": min_event_train_rows,
        "large_move_quantile": large_move_quantile,
        "calibration_method": calibration_method,
        "calibration_fraction": calibration_fraction,
        "transaction_cost_bps": transaction_cost_bps,
    }

    if validation_mode == "walk_forward":
        cross_validation = _run_walk_forward_validation(
            data=data,
            X=X,
            final_split_timestamp=split_timestamp,
            n_splits=n_splits,
            embargo_days=embargo_days,
            sklearn=sklearn,
            **common_config,
        )
        event_gates = cross_validation.get("event_gates", {})
    else:
        cross_validation = {
            "mode": "single_holdout",
            "skipped": "walk-forward validation disabled",
            "event_gates": {},
        }
        event_gates = None

    artifacts = _fit_model_artifacts(
        data=data,
        X=X,
        train_index=train_index,
        sklearn=sklearn,
        random_state=42,
        **common_config,
    )
    predictions = _predict_with_artifacts(
        data=data,
        X=X,
        predict_index=data.index,
        artifacts=artifacts,
        event_gates=event_gates,
        transaction_cost_bps=transaction_cost_bps,
    )

    test_predictions = predictions.loc[predictions["split"] == "test"].copy()
    metrics: dict[str, Any] = {
        "rows": int(len(data)),
        "train_rows": int(len(train_index)),
        "test_rows": int(len(test_index)),
        "horizon_days": int(horizon_days),
        "split_date": str(split_timestamp),
        "split_selection": split_metadata,
        "validation_mode": validation_mode,
        "model_family": model_family,
        "event_modeling": event_modeling,
        "large_move_quantile": float(large_move_quantile),
        "large_move_threshold": float(artifacts["large_move_threshold"]),
        "calibration_method": calibration_method,
        "calibration_fraction": float(calibration_fraction),
        "transaction_cost_bps": float(transaction_cost_bps),
        "model_summary": _model_artifact_summary(artifacts),
        "event_gates": event_gates or {},
        "cross_validation": cross_validation,
    }

    if target in {"return", "both"}:
        metrics["abnormal_return"] = _regression_metrics(
            actual=test_predictions["abnormal_return"],
            predicted=test_predictions["predicted_abnormal_return"],
            mean_absolute_error=mean_absolute_error,
            mean_squared_error=mean_squared_error,
        )
    if target in {"volatility", "both"}:
        metrics["post_news_volatility"] = _regression_metrics(
            actual=test_predictions["post_news_volatility"],
            predicted=test_predictions["predicted_post_news_volatility"],
            mean_absolute_error=mean_absolute_error,
            mean_squared_error=mean_squared_error,
        )

    metrics["large_move"] = _classification_metrics(
        actual=test_predictions["large_move_label"],
        probabilities=test_predictions["predicted_large_move_probability"],
        predicted=(test_predictions["predicted_large_move_probability"] >= 0.5).astype(int),
        sklearn=sklearn,
    )
    metrics["direction"] = _classification_metrics(
        actual=test_predictions["direction_label"],
        probabilities=test_predictions["calibrated_positive_probability"],
        predicted=test_predictions["calibrated_direction"],
        sklearn=sklearn,
    )
    metrics["event_type_calibration"] = _event_calibration_bins(test_predictions)
    metrics["finance_diagnostics"] = _finance_diagnostics(test_predictions, transaction_cost_bps)

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(predictions_path, index=False)
    write_json(metrics_path, metrics)
    write_json(models_dir / "feature_columns.json", list(X.columns))
    joblib.dump(
        {
            "horizon_days": horizon_days,
            "feature_columns": list(X.columns),
            "event_gates": event_gates or {},
            "artifacts": artifacts,
        },
        models_dir / "model_bundle.joblib",
    )
    return metrics


def _filter_labels_for_horizon(labels, horizon_days: int):
    if "horizon_days" not in labels.columns:
        raise RuntimeError("labels.parquet is missing required column horizon_days.")
    filtered = labels[labels["horizon_days"] == horizon_days].copy()
    if filtered.empty:
        available = sorted(labels["horizon_days"].dropna().astype(int).unique().tolist())
        raise RuntimeError(
            f"No labels are available for horizon_days={horizon_days}. "
            f"Available horizons: {available}. Run build-labels --horizon {horizon_days} first."
        )
    return filtered


def _make_feature_matrix(data):
    import pandas as pd

    candidate = data.drop(columns=[column for column in NON_FEATURE_COLUMNS if column in data.columns])
    categorical = [
        column
        for column in [
            "publication_window",
            "entry_price_field",
            "topic",
            "event_type",
            "sector",
            "market_cap_bucket",
            "time_of_day",
        ]
        if column in candidate.columns
    ]
    candidate = pd.get_dummies(candidate, columns=categorical, dummy_na=True)
    for column in candidate.columns:
        if not pd.api.types.is_numeric_dtype(candidate[column]):
            candidate[column] = pd.to_numeric(candidate[column], errors="coerce")
    return candidate


def _fit_model_artifacts(
    data,
    X,
    train_index,
    target: str,
    model_family: str,
    event_modeling: str,
    min_event_train_rows: int,
    large_move_quantile: float,
    calibration_method: str,
    calibration_fraction: float,
    transaction_cost_bps: float,
    sklearn: dict[str, Any],
    random_state: int,
) -> dict[str, Any]:
    train_data = data.loc[train_index]
    threshold = _large_move_threshold(train_data["abnormal_return"], large_move_quantile)
    large_move_train = (train_data["abnormal_return"].abs() >= threshold).astype(int)
    artifacts: dict[str, Any] = {
        "large_move_threshold": threshold,
        "transaction_cost_bps": transaction_cost_bps,
    }

    if target in {"return", "both"}:
        return_model = _make_regressor_model(model_family, sklearn, random_state)
        return_model.fit(X.loc[train_index], train_data["abnormal_return"])
        artifacts["return_model"] = return_model
    if target in {"volatility", "both"}:
        volatility_model = _make_regressor_model(model_family, sklearn, random_state + 1)
        volatility_model.fit(X.loc[train_index], train_data["post_news_volatility"])
        artifacts["volatility_model"] = volatility_model

    artifacts["large_move_bundle"] = _fit_classifier_bundle(
        X=X.loc[train_index],
        y=large_move_train,
        event_types=train_data["event_type"],
        model_family=model_family,
        event_modeling=event_modeling,
        min_event_train_rows=min_event_train_rows,
        calibration_method=calibration_method,
        calibration_fraction=calibration_fraction,
        sklearn=sklearn,
        random_state=random_state + 2,
    )
    artifacts["direction_bundle"] = _fit_classifier_bundle(
        X=X.loc[train_index],
        y=train_data["direction_label"],
        event_types=train_data["event_type"],
        model_family=model_family,
        event_modeling=event_modeling,
        min_event_train_rows=min_event_train_rows,
        calibration_method=calibration_method,
        calibration_fraction=calibration_fraction,
        sklearn=sklearn,
        random_state=random_state + 3,
    )
    return artifacts


def _predict_with_artifacts(
    data,
    X,
    predict_index,
    artifacts: dict[str, Any],
    event_gates: dict[str, Any] | None,
    transaction_cost_bps: float,
):
    import numpy as np

    rows = data.loc[predict_index]
    predictions = rows[
        [
            "article_id",
            "ticker",
            "published_at_utc",
            "headline",
            "topic",
            "event_type",
            "abnormal_return",
            "post_news_volatility",
            "direction_label",
            "split",
        ]
    ].copy()
    predictions["large_move_label"] = (
        rows["abnormal_return"].abs() >= artifacts["large_move_threshold"]
    ).astype(int)

    if "return_model" in artifacts:
        predictions["predicted_abnormal_return"] = artifacts["return_model"].predict(X.loc[predict_index])
    else:
        predictions["predicted_abnormal_return"] = np.nan
    if "volatility_model" in artifacts:
        predictions["predicted_post_news_volatility"] = artifacts["volatility_model"].predict(
            X.loc[predict_index]
        )
    else:
        predictions["predicted_post_news_volatility"] = np.nan

    large_probs, large_scopes, large_models = _predict_classifier_bundle(
        X=X.loc[predict_index],
        event_types=rows["event_type"],
        bundle=artifacts["large_move_bundle"],
    )
    direction_probs, direction_scopes, direction_models = _predict_classifier_bundle(
        X=X.loc[predict_index],
        event_types=rows["event_type"],
        bundle=artifacts["direction_bundle"],
    )
    predictions["predicted_large_move_probability"] = large_probs
    predictions["predicted_positive_abnormal_probability"] = direction_probs
    predictions["calibrated_positive_probability"] = direction_probs
    predictions["predicted_direction"] = (direction_probs >= 0.5).astype(int)
    predictions["calibrated_direction"] = predictions["predicted_direction"]
    predictions["confidence_score"] = np.abs(direction_probs - 0.5) * 2.0
    predictions["model_scope"] = direction_scopes
    predictions["event_model_used"] = direction_models
    predictions["large_move_model_used"] = large_models

    if event_gates is None:
        predictions["event_trade_allowed"] = True
    else:
        predictions["event_trade_allowed"] = [
            bool(event_gates.get(str(event), {}).get("trade_allowed", False))
            for event in predictions["event_type"]
        ]

    direction_sign = predictions["calibrated_direction"].map({0: -1, 1: 1}).astype(int)
    predictions["all_strategy_net_abnormal_return"] = (
        predictions["abnormal_return"] * direction_sign - transaction_cost_bps / 10_000.0
    )
    predictions["suggested_trade_sign"] = np.where(
        predictions["event_trade_allowed"],
        direction_sign,
        0,
    )
    predictions["strategy_net_abnormal_return"] = np.where(
        predictions["suggested_trade_sign"] == 0,
        0.0,
        predictions["abnormal_return"] * predictions["suggested_trade_sign"]
        - transaction_cost_bps / 10_000.0,
    )
    predictions["position_score"] = _position_score(rows, predictions)
    return predictions


def _position_score(rows, predictions):
    import numpy as np

    predicted_return = predictions["predicted_abnormal_return"].fillna(0.0).abs()
    predicted_volatility = predictions["predicted_post_news_volatility"].fillna(
        rows["post_news_volatility"].abs().median()
    )
    volatility_adjustment = np.tanh(predicted_return / (predicted_volatility.abs() + EPSILON))
    if "liquidity" in rows.columns:
        liquidity_adjustment = rows["liquidity"].fillna(0.0).clip(lower=0.0, upper=20.0) / 20.0
    else:
        liquidity_adjustment = 1.0
    score = (
        predictions["predicted_large_move_probability"].fillna(0.0)
        * predictions["confidence_score"].fillna(0.0)
        * (0.5 + 0.5 * volatility_adjustment)
        * (0.5 + 0.5 * liquidity_adjustment)
    )
    return score.clip(lower=0.0, upper=1.0)


def _fit_classifier_bundle(
    X,
    y,
    event_types,
    model_family: str,
    event_modeling: str,
    min_event_train_rows: int,
    calibration_method: str,
    calibration_fraction: float,
    sklearn: dict[str, Any],
    random_state: int,
) -> dict[str, Any]:
    y = y.astype(int)
    bundle: dict[str, Any] = {
        "pooled": _fit_calibrated_classifier(
            X=X,
            y=y,
            model_family=model_family,
            calibration_method=calibration_method,
            calibration_fraction=calibration_fraction,
            sklearn=sklearn,
            random_state=random_state,
            scope_name="pooled",
        ),
        "event_models": {},
        "event_reasons": {},
    }
    if event_modeling != "event_specific":
        return bundle

    normalized_events = event_types.fillna("general").astype(str)
    for event_type in sorted(set(normalized_events) | SUPPORTED_EVENT_TYPES):
        event_mask = normalized_events == event_type
        event_rows = int(event_mask.sum())
        if event_rows < min_event_train_rows:
            bundle["event_reasons"][event_type] = (
                f"insufficient rows: {event_rows} < {min_event_train_rows}"
            )
            continue
        event_y = y.loc[event_mask]
        if event_y.nunique() < 2:
            bundle["event_reasons"][event_type] = "only one target class"
            continue
        bundle["event_models"][event_type] = _fit_calibrated_classifier(
            X=X.loc[event_mask],
            y=event_y,
            model_family=model_family,
            calibration_method=calibration_method,
            calibration_fraction=calibration_fraction,
            sklearn=sklearn,
            random_state=random_state + event_rows,
            scope_name=f"event:{event_type}",
        )
    return bundle


def _fit_calibrated_classifier(
    X,
    y,
    model_family: str,
    calibration_method: str,
    calibration_fraction: float,
    sklearn: dict[str, Any],
    random_state: int,
    scope_name: str,
) -> dict[str, Any]:
    y = y.astype(int)
    if y.nunique() < 2:
        return {
            "scope": scope_name,
            "kind": "constant",
            "constant_probability": float(y.mean()) if len(y) else 0.5,
            "train_rows": int(len(y)),
            "calibration_rows": 0,
            "calibration": {"type": "none", "reason": "one target class"},
        }

    fit_index, calibration_index = _fit_calibration_split(y, calibration_fraction)
    estimator = _make_classifier_model(model_family, sklearn, random_state)
    estimator.fit(X.loc[fit_index], y.loc[fit_index])

    calibration = {"type": "identity", "rows": 0}
    if len(calibration_index) and y.loc[calibration_index].nunique() > 1:
        raw_probabilities = _estimator_positive_probability(estimator, X.loc[calibration_index])
        calibration = _fit_probability_calibrator(
            probabilities=raw_probabilities,
            y=y.loc[calibration_index],
            method=calibration_method,
            sklearn=sklearn,
        )
    return {
        "scope": scope_name,
        "kind": "model",
        "estimator": estimator,
        "train_rows": int(len(fit_index)),
        "calibration_rows": int(len(calibration_index)),
        "calibration": calibration,
        "model_family_used": _model_family_used(estimator),
    }


def _fit_calibration_split(y, calibration_fraction: float):
    if calibration_fraction <= 0 or len(y) < 10:
        return y.index, []
    calibration_rows = max(2, int(math.ceil(len(y) * calibration_fraction)))
    calibration_rows = min(calibration_rows, len(y) - 2)
    fit_index = y.index[:-calibration_rows]
    calibration_index = y.index[-calibration_rows:]
    if y.loc[fit_index].nunique() < 2:
        return y.index, []
    return fit_index, calibration_index


def _make_classifier_model(model_family: str, sklearn: dict[str, Any], random_state: int):
    Pipeline = sklearn["Pipeline"]
    SimpleImputer = sklearn["SimpleImputer"]
    StandardScaler = sklearn["StandardScaler"]
    LogisticRegression = sklearn["LogisticRegression"]
    if model_family == "hist_gradient_boosting":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    sklearn["HistGradientBoostingClassifier"](
                        max_iter=150,
                        learning_rate=0.05,
                        max_leaf_nodes=15,
                        l2_regularization=0.1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if model_family == "random_forest":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    sklearn["RandomForestClassifier"](
                        n_estimators=300,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def _make_regressor_model(model_family: str, sklearn: dict[str, Any], random_state: int):
    Pipeline = sklearn["Pipeline"]
    SimpleImputer = sklearn["SimpleImputer"]
    if model_family == "random_forest":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    sklearn["RandomForestRegressor"](
                        n_estimators=300,
                        min_samples_leaf=3,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                sklearn["HistGradientBoostingRegressor"](
                    max_iter=150,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    l2_regularization=0.1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _fit_probability_calibrator(probabilities, y, method: str, sklearn: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    clipped = np.clip(probabilities, EPSILON, 1.0 - EPSILON)
    if method == "isotonic":
        calibrator = sklearn["IsotonicRegression"](out_of_bounds="clip")
        calibrator.fit(clipped, y)
        return {"type": "isotonic", "model": calibrator, "rows": int(len(y))}
    calibrator = sklearn["LogisticRegression"](max_iter=1000)
    calibrator.fit(clipped.reshape(-1, 1), y)
    return {"type": "sigmoid", "model": calibrator, "rows": int(len(y))}


def _apply_probability_calibrator(probabilities, calibration: dict[str, Any]):
    import numpy as np

    clipped = np.clip(probabilities, EPSILON, 1.0 - EPSILON)
    calibration_type = calibration.get("type")
    if calibration_type == "isotonic":
        return np.clip(calibration["model"].predict(clipped), EPSILON, 1.0 - EPSILON)
    if calibration_type == "sigmoid":
        return np.clip(calibration["model"].predict_proba(clipped.reshape(-1, 1))[:, 1], EPSILON, 1.0 - EPSILON)
    return clipped


def _predict_classifier_bundle(X, event_types, bundle: dict[str, Any]):
    import numpy as np

    event_values = event_types.fillna("general").astype(str).tolist()
    probabilities = np.zeros(len(X), dtype=float)
    scopes: list[str] = []
    models: list[str] = []
    for position, (index, event_type) in enumerate(zip(X.index, event_values, strict=True)):
        if event_type in bundle.get("event_models", {}):
            model = bundle["event_models"][event_type]
            scopes.append("event_specific")
            models.append(event_type)
        else:
            model = bundle["pooled"]
            scopes.append("pooled")
            models.append("pooled")
        probabilities[position] = _predict_single_classifier_probability(model, X.loc[[index]])[0]
    return probabilities, scopes, models


def _predict_single_classifier_probability(model: dict[str, Any], X):
    import numpy as np

    if model.get("kind") == "constant":
        return np.repeat(float(model.get("constant_probability", 0.5)), len(X))
    raw = _estimator_positive_probability(model["estimator"], X)
    return _apply_probability_calibrator(raw, model.get("calibration", {"type": "identity"}))


def _estimator_positive_probability(estimator, X):
    import numpy as np

    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    scores = estimator.decision_function(X)
    return 1.0 / (1.0 + np.exp(-scores))


def _model_family_used(estimator) -> str:
    if hasattr(estimator, "named_steps"):
        return estimator.named_steps["model"].__class__.__name__
    return estimator.__class__.__name__


def _large_move_threshold(returns, quantile: float) -> float:
    threshold = float(returns.abs().quantile(quantile))
    if threshold == threshold and threshold > 0:
        return threshold
    return float(returns.abs().max() or 0.0)


def _run_walk_forward_validation(
    data,
    X,
    final_split_timestamp,
    n_splits: int,
    embargo_days: int,
    target: str,
    model_family: str,
    event_modeling: str,
    min_event_train_rows: int,
    large_move_quantile: float,
    calibration_method: str,
    calibration_fraction: float,
    transaction_cost_bps: float,
    sklearn: dict[str, Any],
) -> dict[str, Any]:
    import pandas as pd

    folds, skipped = build_walk_forward_folds(
        data=data,
        final_split_timestamp=final_split_timestamp,
        n_splits=n_splits,
        embargo_days=embargo_days,
    )
    result: dict[str, Any] = {
        "mode": "walk_forward",
        "requested_splits": int(n_splits),
        "embargo_days": int(embargo_days),
        "folds": [],
        "skipped_folds": skipped,
        "event_gates": {},
    }
    if not folds:
        result["skipped"] = "no usable walk-forward folds"
        return result

    validation_predictions = []
    for fold in folds:
        artifacts = _fit_model_artifacts(
            data=data,
            X=X,
            train_index=fold["train_index"],
            target=target,
            model_family=model_family,
            event_modeling=event_modeling,
            min_event_train_rows=min_event_train_rows,
            large_move_quantile=large_move_quantile,
            calibration_method=calibration_method,
            calibration_fraction=calibration_fraction,
            transaction_cost_bps=transaction_cost_bps,
            sklearn=sklearn,
            random_state=1000 + fold["fold"],
        )
        fold_predictions = _predict_with_artifacts(
            data=data,
            X=X,
            predict_index=fold["validation_index"],
            artifacts=artifacts,
            event_gates=None,
            transaction_cost_bps=transaction_cost_bps,
        )
        validation_predictions.append(fold_predictions.assign(fold=fold["fold"]))
        fold_metrics: dict[str, Any] = {
            "fold": fold["fold"],
            "train_rows": fold["train_rows"],
            "validation_rows": fold["validation_rows"],
            "train_start": fold["train_start"],
            "train_end": fold["train_end"],
            "validation_start": fold["validation_start"],
            "validation_end": fold["validation_end"],
            "large_move_threshold": float(artifacts["large_move_threshold"]),
            "model_summary": _model_artifact_summary(artifacts),
            "large_move": _classification_metrics(
                actual=fold_predictions["large_move_label"],
                probabilities=fold_predictions["predicted_large_move_probability"],
                predicted=(fold_predictions["predicted_large_move_probability"] >= 0.5).astype(int),
                sklearn=sklearn,
            ),
            "direction": _classification_metrics(
                actual=fold_predictions["direction_label"],
                probabilities=fold_predictions["calibrated_positive_probability"],
                predicted=fold_predictions["calibrated_direction"],
                sklearn=sklearn,
            ),
            "finance_diagnostics": _finance_diagnostics(fold_predictions, transaction_cost_bps),
        }
        if target in {"return", "both"}:
            fold_metrics["abnormal_return"] = _regression_metrics(
                actual=fold_predictions["abnormal_return"],
                predicted=fold_predictions["predicted_abnormal_return"],
                mean_absolute_error=sklearn["mean_absolute_error"],
                mean_squared_error=sklearn["mean_squared_error"],
            )
        if target in {"volatility", "both"}:
            fold_metrics["post_news_volatility"] = _regression_metrics(
                actual=fold_predictions["post_news_volatility"],
                predicted=fold_predictions["predicted_post_news_volatility"],
                mean_absolute_error=sklearn["mean_absolute_error"],
                mean_squared_error=sklearn["mean_squared_error"],
            )
        result["folds"].append(fold_metrics)

    validation_frame = pd.concat(validation_predictions, ignore_index=True)
    gate_min_rows = max(10, min_event_train_rows // 3)
    result["event_gates"] = _build_event_gates(
        validation_frame,
        transaction_cost_bps=transaction_cost_bps,
        min_rows=gate_min_rows,
    )
    result["summary"] = _summarize_cross_validation(result["folds"])
    result["validation_finance_diagnostics"] = _finance_diagnostics(validation_frame, transaction_cost_bps)
    return result


def _build_event_gates(predictions, transaction_cost_bps: float, min_rows: int) -> dict[str, Any]:
    if predictions.empty:
        return {}
    positive_rate = float(predictions["direction_label"].mean())
    baseline_accuracy = max(positive_rate, 1.0 - positive_rate)
    gates: dict[str, Any] = {}
    for event_type, group in predictions.groupby("event_type", sort=True):
        rows = int(len(group))
        hit_rate = float((group["calibrated_direction"] == group["direction_label"]).mean())
        net_return = float(group["all_strategy_net_abnormal_return"].mean())
        reasons: list[str] = []
        if rows < min_rows:
            reasons.append(f"rows {rows} < {min_rows}")
        if hit_rate <= baseline_accuracy:
            reasons.append("hit-rate lift <= 0")
        if net_return <= 0:
            reasons.append("validation net return <= 0")
        gates[str(event_type)] = {
            "trade_allowed": not reasons,
            "rows": rows,
            "min_rows": int(min_rows),
            "validation_hit_rate": hit_rate,
            "baseline_direction_accuracy": baseline_accuracy,
            "hit_rate_lift": float(hit_rate - baseline_accuracy),
            "validation_mean_net_abnormal_return": net_return,
            "transaction_cost_bps": float(transaction_cost_bps),
            "reason": "allowed" if not reasons else "; ".join(reasons),
        }
    return gates


def _classification_metrics(actual, probabilities, predicted, sklearn: dict[str, Any]) -> dict[str, Any]:
    actual = actual.astype(int)
    predicted = predicted.astype(int)
    metrics: dict[str, Any] = {
        "accuracy": float(sklearn["accuracy_score"](actual, predicted)),
        "precision": float(sklearn["precision_score"](actual, predicted, zero_division=0)),
        "recall": float(sklearn["recall_score"](actual, predicted, zero_division=0)),
        "f1": float(sklearn["f1_score"](actual, predicted, zero_division=0)),
        "brier_score": float(sklearn["brier_score_loss"](actual, probabilities)),
        "positive_rate": float(actual.mean()),
        "predicted_positive_rate": float(predicted.mean()),
    }
    if actual.nunique() > 1:
        metrics["auc"] = float(sklearn["roc_auc_score"](actual, probabilities))
        metrics["log_loss"] = float(sklearn["log_loss"](actual, probabilities, labels=[0, 1]))
    else:
        metrics["auc"] = "undefined: evaluation split has one class"
        metrics["log_loss"] = "undefined: evaluation split has one class"
    metrics["calibration_bins"] = _calibration_bins(actual, probabilities)
    return metrics


def _regression_metrics(actual, predicted, mean_absolute_error, mean_squared_error) -> dict[str, float]:
    if len(actual) == 0:
        return {"rmse": math.nan, "mae": math.nan, "correlation": math.nan}
    mse = mean_squared_error(actual, predicted)
    correlation = actual.corr(predicted) if len(actual) > 1 else math.nan
    return {
        "rmse": float(math.sqrt(mse)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "correlation": float(correlation) if correlation == correlation else math.nan,
    }


def _calibration_bins(actual, probabilities, bins: int = 5) -> list[dict[str, Any]]:
    actual_values = [int(value) for value in actual]
    probability_values = [float(value) for value in probabilities]
    rows: list[dict[str, Any]] = []
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        if index == bins - 1:
            selected = [
                (label, probability)
                for label, probability in zip(actual_values, probability_values, strict=True)
                if lower <= probability <= upper
            ]
        else:
            selected = [
                (label, probability)
                for label, probability in zip(actual_values, probability_values, strict=True)
                if lower <= probability < upper
            ]
        if not selected:
            rows.append(
                {
                    "bin": index + 1,
                    "lower": lower,
                    "upper": upper,
                    "rows": 0,
                    "avg_predicted_probability": math.nan,
                    "actual_positive_rate": math.nan,
                }
            )
            continue
        labels = [label for label, _ in selected]
        selected_probabilities = [probability for _, probability in selected]
        rows.append(
            {
                "bin": index + 1,
                "lower": lower,
                "upper": upper,
                "rows": len(selected),
                "avg_predicted_probability": float(sum(selected_probabilities) / len(selected_probabilities)),
                "actual_positive_rate": float(sum(labels) / len(labels)),
            }
        )
    return rows


def _event_calibration_bins(predictions) -> dict[str, Any]:
    bins: dict[str, Any] = {}
    for event_type, group in predictions.groupby("event_type", sort=True):
        bins[str(event_type)] = _calibration_bins(
            group["direction_label"],
            group["calibrated_positive_probability"],
        )
    return bins


def _finance_diagnostics(predictions, transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS) -> dict[str, Any]:
    import pandas as pd

    if predictions.empty:
        return {}
    predictions = predictions.copy()
    predictions["published_at_utc"] = pd.to_datetime(
        predictions["published_at_utc"],
        utc=True,
        errors="coerce",
    )
    if "event_type" not in predictions.columns:
        predictions["event_type"] = predictions["topic"] if "topic" in predictions.columns else "general"
    if "calibrated_positive_probability" not in predictions.columns:
        predictions["calibrated_positive_probability"] = predictions.get(
            "predicted_positive_abnormal_probability",
            0.5,
        )
    if "calibrated_direction" not in predictions.columns:
        predictions["calibrated_direction"] = (
            predictions["calibrated_positive_probability"] >= 0.5
        ).astype(int)
    if "confidence_score" not in predictions.columns:
        predictions["confidence_score"] = (
            predictions["calibrated_positive_probability"] - 0.5
        ).abs() * 2.0
    direction_sign = predictions["calibrated_direction"].map({0: -1, 1: 1}).fillna(0)
    cost = transaction_cost_bps / 10_000.0
    if "all_strategy_net_abnormal_return" not in predictions.columns:
        predictions["all_strategy_net_abnormal_return"] = predictions["abnormal_return"] * direction_sign - cost
    if "suggested_trade_sign" not in predictions.columns:
        predictions["suggested_trade_sign"] = direction_sign
    if "strategy_net_abnormal_return" not in predictions.columns:
        predictions["strategy_net_abnormal_return"] = predictions["abnormal_return"] * predictions[
            "suggested_trade_sign"
        ] - cost

    traded = predictions[predictions["suggested_trade_sign"] != 0]
    high_confidence = predictions.sort_values("confidence_score", ascending=False).head(
        max(1, math.ceil(len(predictions) * 0.1))
    )
    top_probability = predictions.sort_values(
        "calibrated_positive_probability",
        ascending=False,
    ).head(max(1, math.ceil(len(predictions) * 0.1)))
    bottom_probability = predictions.sort_values(
        "calibrated_positive_probability",
        ascending=True,
    ).head(max(1, math.ceil(len(predictions) * 0.1)))
    positive_rate = float(predictions["direction_label"].mean())
    baseline_direction_accuracy = max(positive_rate, 1.0 - positive_rate)
    diagnostics: dict[str, Any] = {
        "baseline_positive_rate": positive_rate,
        "baseline_direction_accuracy": baseline_direction_accuracy,
        "all_strategy_hit_rate": float(
            (predictions["calibrated_direction"] == predictions["direction_label"]).mean()
        ),
        "all_strategy_mean_net_abnormal_return": float(
            predictions["all_strategy_net_abnormal_return"].mean()
        ),
        "gated_trade_rows": int(len(traded)),
        "gated_trade_fraction": float(len(traded) / len(predictions)),
        "gated_strategy_mean_net_abnormal_return": float(
            traded["strategy_net_abnormal_return"].mean()
        )
        if not traded.empty
        else 0.0,
        "gated_strategy_total_net_abnormal_return": float(
            predictions["strategy_net_abnormal_return"].sum()
        ),
        "max_strategy_drawdown": _max_drawdown(
            predictions.sort_values("published_at_utc")["strategy_net_abnormal_return"].tolist()
        ),
        "high_confidence_rows": int(len(high_confidence)),
        "high_confidence_direction_accuracy": float(
            (high_confidence["calibrated_direction"] == high_confidence["direction_label"]).mean()
        ),
        "high_confidence_mean_net_abnormal_return": float(
            high_confidence["all_strategy_net_abnormal_return"].mean()
        ),
        "top_decile_avg_net_return": float(
            high_confidence["all_strategy_net_abnormal_return"].mean()
        ),
        "top_probability_decile_rows": int(len(top_probability)),
        "bottom_probability_decile_rows": int(len(bottom_probability)),
        "top_probability_decile_avg_net_long_return": float(
            (top_probability["abnormal_return"] - cost).mean()
        ),
        "bottom_probability_decile_avg_net_short_return": float(
            (-bottom_probability["abnormal_return"] - cost).mean()
        ),
        "long_short_spread_after_costs": float(
            top_probability["abnormal_return"].mean()
            - bottom_probability["abnormal_return"].mean()
            - 2 * cost
        ),
        "transaction_cost_bps": float(transaction_cost_bps),
    }
    diagnostics["high_confidence_hit_rate_lift_vs_baseline"] = float(
        diagnostics["high_confidence_direction_accuracy"] - baseline_direction_accuracy
    )
    diagnostics["long_short_mean_net_return_per_leg"] = float(
        (
            diagnostics["top_probability_decile_avg_net_long_return"]
            + diagnostics["bottom_probability_decile_avg_net_short_return"]
        )
        / 2.0
    )
    threshold = predictions["abnormal_return"].abs().quantile(0.75)
    large_moves = predictions[predictions["abnormal_return"].abs() >= threshold]
    diagnostics["large_move_rows"] = int(len(large_moves))
    diagnostics["large_move_direction_accuracy"] = float(
        (large_moves["calibrated_direction"] == large_moves["direction_label"]).mean()
    )
    diagnostics["average_win_size"] = _average_win_loss(predictions, wins=True)
    diagnostics["average_loss_size"] = _average_win_loss(predictions, wins=False)
    diagnostics["profit_factor"] = _profit_factor(predictions["strategy_net_abnormal_return"])
    diagnostics["sharpe_like"] = _sharpe_like(predictions["strategy_net_abnormal_return"])
    diagnostics["turnover"] = float((predictions["suggested_trade_sign"] != 0).mean())
    diagnostics["decile_returns"] = _probability_decile_table(predictions, cost)
    diagnostics["confidence_buckets"] = _confidence_bucket_table(predictions)
    diagnostics["monthly_performance"] = _group_performance(
        predictions,
        group_labels=predictions["published_at_utc"].dt.strftime("%Y-%m"),
    )
    diagnostics["event_type_performance"] = _group_performance(predictions, predictions["event_type"])
    return diagnostics


def _probability_decile_table(predictions, cost: float) -> list[dict[str, Any]]:
    ordered = predictions.sort_values("calibrated_positive_probability").reset_index(drop=True)
    if ordered.empty:
        return []
    rows: list[dict[str, Any]] = []
    total_rows = len(ordered)
    ordered["probability_decile"] = [
        min(10, int(index * 10 / total_rows) + 1) for index in range(total_rows)
    ]
    for decile, group in ordered.groupby("probability_decile", sort=True):
        rows.append(
            {
                "decile": int(decile),
                "rows": int(len(group)),
                "avg_predicted_positive_probability": float(
                    group["calibrated_positive_probability"].mean()
                ),
                "avg_abnormal_return": float(group["abnormal_return"].mean()),
                "avg_net_long_return": float((group["abnormal_return"] - cost).mean()),
                "avg_strategy_net_abnormal_return": float(
                    group["strategy_net_abnormal_return"].mean()
                ),
                "positive_rate": float(group["direction_label"].mean()),
            }
        )
    return rows


def _confidence_bucket_table(predictions) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, lower, upper in [
        ("low", 0.0, 0.33),
        ("medium", 0.33, 0.66),
        ("high", 0.66, 1.01),
    ]:
        group = predictions[
            (predictions["confidence_score"] >= lower)
            & (predictions["confidence_score"] < upper)
        ]
        if group.empty:
            rows.append({"bucket": label, "rows": 0})
            continue
        rows.append(
            {
                "bucket": label,
                "rows": int(len(group)),
                "direction_accuracy": float(
                    (group["calibrated_direction"] == group["direction_label"]).mean()
                ),
                "avg_strategy_net_abnormal_return": float(
                    group["strategy_net_abnormal_return"].mean()
                ),
            }
        )
    return rows


def _group_performance(predictions, group_labels) -> list[dict[str, Any]]:
    grouped = predictions.assign(_group=group_labels.fillna("unknown"))
    rows: list[dict[str, Any]] = []
    for group_name, group in grouped.groupby("_group", sort=True):
        rows.append(
            {
                "group": str(group_name),
                "rows": int(len(group)),
                "trade_allowed_rows": int(group["event_trade_allowed"].sum())
                if "event_trade_allowed" in group
                else int(len(group)),
                "direction_accuracy": float(
                    (group["calibrated_direction"] == group["direction_label"]).mean()
                ),
                "avg_abnormal_return": float(group["abnormal_return"].mean()),
                "avg_all_strategy_net_abnormal_return": float(
                    group["all_strategy_net_abnormal_return"].mean()
                ),
                "avg_strategy_net_abnormal_return": float(
                    group["strategy_net_abnormal_return"].mean()
                ),
                "avg_confidence": float(group["confidence_score"].mean()),
            }
        )
    return rows


def _average_win_loss(predictions, wins: bool) -> float:
    values = predictions["strategy_net_abnormal_return"]
    selected = values[values > 0] if wins else values[values < 0]
    if selected.empty:
        return 0.0
    return float(selected.mean())


def _profit_factor(values) -> float:
    gains = float(values[values > 0].sum())
    losses = abs(float(values[values < 0].sum()))
    if losses == 0:
        return math.inf if gains > 0 else 0.0
    return gains / losses


def _sharpe_like(values) -> float:
    std = float(values.std())
    if std == 0 or std != std:
        return 0.0
    return float(values.mean() / std * math.sqrt(len(values)))


def _max_drawdown(returns: list[float]) -> float:
    cumulative = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for value in returns:
        cumulative += float(value)
        peak = max(peak, cumulative)
        max_drawdown = min(max_drawdown, cumulative - peak)
    return float(abs(max_drawdown))


def _model_artifact_summary(artifacts: dict[str, Any]) -> dict[str, Any]:
    return {
        "large_move": _classifier_bundle_summary(artifacts.get("large_move_bundle", {})),
        "direction": _classifier_bundle_summary(artifacts.get("direction_bundle", {})),
        "has_return_model": "return_model" in artifacts,
        "has_volatility_model": "volatility_model" in artifacts,
    }


def _classifier_bundle_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    event_models = bundle.get("event_models", {})
    return {
        "pooled": _classifier_summary(bundle.get("pooled", {})),
        "event_model_count": len(event_models),
        "event_models": {
            event_type: _classifier_summary(model)
            for event_type, model in sorted(event_models.items())
        },
        "event_reasons": bundle.get("event_reasons", {}),
    }


def _classifier_summary(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "scope": model.get("scope", ""),
        "kind": model.get("kind", ""),
        "train_rows": model.get("train_rows", 0),
        "calibration_rows": model.get("calibration_rows", 0),
        "calibration_type": model.get("calibration", {}).get("type", "unknown"),
        "model_family_used": model.get("model_family_used", model.get("kind", "")),
    }


def _summarize_cross_validation(folds: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"fold_count": len(folds)}
    for section in [
        "abnormal_return",
        "post_news_volatility",
        "large_move",
        "direction",
        "finance_diagnostics",
    ]:
        section_summary: dict[str, float] = {}
        keys = sorted(
            {
                key
                for fold in folds
                if isinstance(fold.get(section), dict)
                for key, value in fold[section].items()
                if isinstance(value, Number) and value == value
            }
        )
        for key in keys:
            values = [
                float(fold[section][key])
                for fold in folds
                if isinstance(fold.get(section), dict)
                and isinstance(fold[section].get(key), Number)
                and fold[section][key] == fold[section][key]
            ]
            if values:
                section_summary[f"mean_{key}"] = float(sum(values) / len(values))
        if section_summary:
            summary[section] = section_summary
    return summary


def _coerce_utc_timestamp(value: str):
    import pandas as pd

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def select_automatic_split(published_at) -> tuple[Any, dict[str, Any]]:
    import pandas as pd

    times = pd.Series(pd.to_datetime(published_at, utc=True)).sort_values().reset_index(drop=True)
    if len(times) < 2:
        raise RuntimeError("At least two joined feature/label rows are required for a time split.")

    unique_times = times.drop_duplicates().reset_index(drop=True)
    if len(unique_times) < 2:
        raise RuntimeError("Automatic time split requires at least two distinct publication timestamps.")

    min_time = times.min()
    max_time = times.max()
    date_span_days = _days_between(min_time, max_time)
    preferred_train_rows = PREFERRED_MIN_TRAIN_ROWS if len(times) >= MIN_LARGE_DATASET_ROWS else 1
    preferred_test_rows = PREFERRED_MIN_TEST_ROWS if len(times) >= MIN_LARGE_DATASET_ROWS else 1

    candidates: list[dict[str, Any]] = []
    for timestamp in unique_times.iloc[1:]:
        train_rows = int((times < timestamp).sum())
        test_rows = int(len(times) - train_rows)
        if train_rows <= 0 or test_rows <= 0:
            continue
        candidates.append(
            {
                "timestamp": timestamp,
                "train_rows": train_rows,
                "test_rows": test_rows,
                "test_fraction": test_rows / len(times),
                "test_window_days": _days_between(timestamp, max_time),
            }
        )

    if not candidates:
        raise RuntimeError("Automatic time split could not find a non-empty chronological holdout.")

    relaxed_guardrails: list[str] = []
    candidate_pool = candidates
    row_guard_candidates = [
        candidate
        for candidate in candidate_pool
        if candidate["train_rows"] >= preferred_train_rows
        and candidate["test_rows"] >= preferred_test_rows
    ]
    if row_guard_candidates:
        candidate_pool = row_guard_candidates
    else:
        relaxed_guardrails.append("minimum_row_counts")

    preferred_test_window_days = PREFERRED_TEST_WINDOW_DAYS if date_span_days >= LONG_SPAN_DAYS else 0.0
    if preferred_test_window_days:
        window_guard_candidates = [
            candidate
            for candidate in candidate_pool
            if candidate["test_window_days"] >= preferred_test_window_days
        ]
        if window_guard_candidates:
            candidate_pool = window_guard_candidates
        else:
            relaxed_guardrails.append("minimum_test_window_days")

    selected = min(
        candidate_pool,
        key=lambda candidate: (
            abs(candidate["test_fraction"] - DEFAULT_TEST_FRACTION),
            abs(candidate["test_rows"] - len(times) * DEFAULT_TEST_FRACTION),
            candidate["timestamp"],
        ),
    )
    return selected["timestamp"], _split_metadata(
        times=times,
        split_timestamp=selected["timestamp"],
        mode="automatic_guarded_80_20",
        relaxed_guardrails=relaxed_guardrails,
        candidate_count=len(candidates),
        preferred_train_rows=preferred_train_rows,
        preferred_test_rows=preferred_test_rows,
        preferred_test_window_days=preferred_test_window_days,
    )


def describe_time_split(published_at, split_timestamp, mode: str) -> dict[str, Any]:
    import pandas as pd

    times = pd.Series(pd.to_datetime(published_at, utc=True)).sort_values().reset_index(drop=True)
    return _split_metadata(
        times=times,
        split_timestamp=split_timestamp,
        mode=mode,
        relaxed_guardrails=[],
        candidate_count=None,
        preferred_train_rows=None,
        preferred_test_rows=None,
        preferred_test_window_days=None,
    )


def _split_metadata(
    times,
    split_timestamp,
    mode: str,
    relaxed_guardrails: list[str],
    candidate_count: int | None,
    preferred_train_rows: int | None,
    preferred_test_rows: int | None,
    preferred_test_window_days: float | None,
) -> dict[str, Any]:
    train_times = times[times < split_timestamp]
    test_times = times[times >= split_timestamp]
    train_rows = int(len(train_times))
    test_rows = int(len(test_times))
    rows = int(len(times))
    metadata: dict[str, Any] = {
        "mode": mode,
        "selected_timestamp": str(split_timestamp),
        "selected_date": split_timestamp.date().isoformat(),
        "rows": rows,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "target_test_fraction": DEFAULT_TEST_FRACTION,
        "actual_test_fraction": float(test_rows / rows) if rows else math.nan,
        "date_span_days": _round_float(_days_between(times.min(), times.max())) if rows else 0.0,
        "test_window_days": _round_float(_days_between(split_timestamp, times.max())) if test_rows else 0.0,
        "relaxed_guardrails": relaxed_guardrails,
    }
    if train_rows:
        metadata["train_start"] = str(train_times.min())
        metadata["train_end"] = str(train_times.max())
    if test_rows:
        metadata["test_start"] = str(test_times.min())
        metadata["test_end"] = str(test_times.max())
    if candidate_count is not None:
        metadata["candidate_count"] = candidate_count
    if preferred_train_rows is not None:
        metadata["preferred_min_train_rows"] = preferred_train_rows
    if preferred_test_rows is not None:
        metadata["preferred_min_test_rows"] = preferred_test_rows
    if preferred_test_window_days is not None:
        metadata["preferred_test_window_days"] = preferred_test_window_days
    return metadata


def _days_between(start, end) -> float:
    seconds = (end - start).total_seconds()
    return max(0.0, seconds / 86_400.0)


def _round_float(value: float) -> float:
    return float(round(value, 6))


def build_walk_forward_folds(
    data,
    final_split_timestamp,
    n_splits: int = 5,
    embargo_days: int = DEFAULT_HORIZON_DAYS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import pandas as pd

    training_period = data[data["published_at_utc"] < final_split_timestamp].sort_values(
        ["published_at_utc", "article_id", "ticker"]
    )
    if len(training_period) < 3:
        return [], [{"reason": "fewer than three pre-holdout rows"}]

    effective_splits = min(n_splits, len(training_period) - 1)
    validation_size = len(training_period) // (effective_splits + 1)
    while effective_splits > 0 and validation_size < 1:
        effective_splits -= 1
        validation_size = len(training_period) // (effective_splits + 1)
    if effective_splits < 1 or validation_size < 1:
        return [], [{"reason": "not enough rows to construct walk-forward folds"}]

    starts = range(
        len(training_period) - effective_splits * validation_size,
        len(training_period),
        validation_size,
    )
    embargo_delta = pd.Timedelta(days=embargo_days)
    folds: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for fold_number, start in enumerate(starts, start=1):
        stop = min(start + validation_size, len(training_period))
        validation_rows = training_period.iloc[start:stop]
        if validation_rows.empty:
            skipped.append({"fold": fold_number, "reason": "empty validation window"})
            continue
        validation_start = validation_rows["published_at_utc"].min()
        validation_end = validation_rows["published_at_utc"].max()
        train_cutoff = validation_start - embargo_delta
        train_rows = training_period[training_period["published_at_utc"] < train_cutoff]
        if train_rows.empty:
            skipped.append({"fold": fold_number, "reason": "empty train window after embargo"})
            continue
        folds.append(
            {
                "fold": fold_number,
                "train_index": list(train_rows.index),
                "validation_index": list(validation_rows.index),
                "train_rows": int(len(train_rows)),
                "validation_rows": int(len(validation_rows)),
                "train_start": str(train_rows["published_at_utc"].min()),
                "train_end": str(train_rows["published_at_utc"].max()),
                "validation_start": str(validation_start),
                "validation_end": str(validation_end),
                "embargo_days": int(embargo_days),
            }
        )
    return folds, skipped
