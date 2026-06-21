from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from news_reaction.modeling import (
    _build_event_gates,
    _filter_labels_for_horizon,
    _large_move_threshold,
    build_walk_forward_folds,
    describe_time_split,
    select_automatic_split,
    train_models,
)
from news_reaction.utils import read_json


PANDAS_AVAILABLE = importlib.util.find_spec("pandas") is not None
SKLEARN_AVAILABLE = importlib.util.find_spec("sklearn") is not None
PYARROW_AVAILABLE = importlib.util.find_spec("pyarrow") is not None


@unittest.skipUnless(PANDAS_AVAILABLE, "pandas is not installed")
class SplitSelectionTests(unittest.TestCase):
    def test_automatic_split_balanced_rows(self) -> None:
        import pandas as pd

        timestamps = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
        split_timestamp, metadata = select_automatic_split(timestamps)

        self.assertEqual(str(split_timestamp), str(timestamps[80]))
        self.assertEqual(metadata["train_rows"], 80)
        self.assertEqual(metadata["test_rows"], 20)
        self.assertEqual(metadata["relaxed_guardrails"], [])

    def test_automatic_split_prefers_minimum_test_window_for_long_spread(self) -> None:
        import pandas as pd

        timestamps = pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")
        split_timestamp, metadata = select_automatic_split(timestamps)

        self.assertEqual(str(split_timestamp), str(timestamps[32]))
        self.assertEqual(metadata["train_rows"], 32)
        self.assertEqual(metadata["test_rows"], 8)
        self.assertGreaterEqual(metadata["test_window_days"], 7.0)

    def test_automatic_split_relaxes_window_guard_for_clumped_data(self) -> None:
        import pandas as pd

        timestamps = pd.to_datetime(
            ["2024-01-01T12:00:00Z"] * 80 + ["2024-02-15T12:00:00Z"] * 20,
            utc=True,
        )
        split_timestamp, metadata = select_automatic_split(timestamps)

        self.assertEqual(str(split_timestamp), "2024-02-15 12:00:00+00:00")
        self.assertEqual(metadata["train_rows"], 80)
        self.assertEqual(metadata["test_rows"], 20)
        self.assertIn("minimum_test_window_days", metadata["relaxed_guardrails"])

    def test_automatic_split_tiny_dataset_still_uses_valid_chronological_holdout(self) -> None:
        import pandas as pd

        timestamps = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
        split_timestamp, metadata = select_automatic_split(timestamps)

        self.assertEqual(str(split_timestamp), str(timestamps[2]))
        self.assertEqual(metadata["train_rows"], 2)
        self.assertEqual(metadata["test_rows"], 1)
        self.assertEqual(metadata["preferred_min_train_rows"], 1)
        self.assertEqual(metadata["preferred_min_test_rows"], 1)

    def test_manual_split_metadata_bypasses_automatic_mode(self) -> None:
        import pandas as pd

        timestamps = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
        split_timestamp = pd.Timestamp("2024-01-06", tz="UTC")
        metadata = describe_time_split(timestamps, split_timestamp, mode="manual")

        self.assertEqual(metadata["mode"], "manual")
        self.assertEqual(metadata["train_rows"], 5)
        self.assertEqual(metadata["test_rows"], 5)

    def test_walk_forward_folds_are_chronological_and_embargoed(self) -> None:
        import pandas as pd

        data = pd.DataFrame(
            {
                "article_id": [f"a{i}" for i in range(20)],
                "ticker": ["AAPL"] * 20,
                "published_at_utc": pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC"),
            }
        )
        final_split_timestamp = pd.Timestamp("2024-01-16", tz="UTC")
        folds, skipped = build_walk_forward_folds(
            data=data,
            final_split_timestamp=final_split_timestamp,
            n_splits=3,
            embargo_days=1,
        )

        self.assertEqual(skipped, [])
        self.assertEqual(len(folds), 3)
        for fold in folds:
            train_times = data.loc[fold["train_index"], "published_at_utc"]
            validation_times = data.loc[fold["validation_index"], "published_at_utc"]
            self.assertLess(train_times.max(), validation_times.min())
            self.assertLess(train_times.max(), validation_times.min() - pd.Timedelta(days=1))

    def test_missing_requested_horizon_has_clear_error(self) -> None:
        import pandas as pd

        labels = pd.DataFrame({"horizon_days": [3, 3], "article_id": ["a", "b"], "ticker": ["A", "B"]})
        with self.assertRaisesRegex(RuntimeError, "Available horizons: \\[3\\]"):
            _filter_labels_for_horizon(labels, 1)

    def test_large_move_threshold_uses_supplied_training_returns_only(self) -> None:
        import pandas as pd

        train_returns = pd.Series([0.0, 0.01, -0.02, 0.03])
        self.assertAlmostEqual(_large_move_threshold(train_returns, 0.75), 0.0225)

    def test_event_gates_use_validation_predictions(self) -> None:
        import pandas as pd

        predictions = pd.DataFrame(
            {
                "event_type": ["earnings"] * 12 + ["product_news"] * 12,
                "direction_label": [1, 0] * 12,
                "calibrated_direction": [1, 0] * 6 + [0, 1] * 6,
                "all_strategy_net_abnormal_return": [0.002] * 12 + [-0.002] * 12,
            }
        )
        gates = _build_event_gates(predictions, transaction_cost_bps=10.0, min_rows=10)

        self.assertTrue(gates["earnings"]["trade_allowed"])
        self.assertFalse(gates["product_news"]["trade_allowed"])
        self.assertIn("validation net return", gates["product_news"]["reason"])


@unittest.skipUnless(
    PANDAS_AVAILABLE and SKLEARN_AVAILABLE and PYARROW_AVAILABLE,
    "pandas, scikit-learn, and pyarrow are required",
)
class TrainModelsTests(unittest.TestCase):
    def test_train_models_writes_split_selection_and_cross_validation_metrics(self) -> None:
        import pandas as pd

        rows = 30
        timestamps = pd.date_range("2024-01-01", periods=rows, freq="D", tz="UTC")
        features = pd.DataFrame(
            {
                "article_id": [f"a{i}" for i in range(rows)],
                "ticker": ["AAPL"] * rows,
                "company": ["Apple Inc."] * rows,
                "source": ["globenewswire"] * rows,
                "headline": [f"Apple release {i}" for i in range(rows)],
                "body": [f"Body text {i}" for i in range(rows)],
                "published_at_utc": timestamps,
                "aligned_session": [timestamp.date().isoformat() for timestamp in timestamps],
                "publication_window": ["market_hours"] * rows,
                "entry_price_field": ["close"] * rows,
                "topic": ["earnings" if i % 2 else "analyst" for i in range(rows)],
                "event_type": ["earnings" if i % 2 else "analyst_rating" for i in range(rows)],
                "sector": ["Information Technology"] * rows,
                "market_cap_bucket": ["mega"] * rows,
                "time_of_day": ["market_open" if i % 2 else "after_close" for i in range(rows)],
                "sentiment_compound": [(i % 7 - 3) / 10 for i in range(rows)],
                "feature_signal": [i / rows for i in range(rows)],
            }
        )
        labels = pd.DataFrame(
            {
                "article_id": [f"a{i}" for i in range(rows)],
                "ticker": ["AAPL"] * rows,
                "horizon_days": [1] * rows,
                "entry_session": [timestamp.date().isoformat() for timestamp in timestamps],
                "exit_session": [timestamp.date().isoformat() for timestamp in timestamps],
                "entry_price": [100.0] * rows,
                "exit_price": [100.0 + (i % 5) for i in range(rows)],
                "benchmark_entry_price": [100.0] * rows,
                "benchmark_exit_price": [100.0 + (i % 3) for i in range(rows)],
                "stock_return": [(i % 5) / 100 for i in range(rows)],
                "benchmark_return": [(i % 3) / 100 for i in range(rows)],
                "abnormal_return": [((i % 5) - (i % 3)) / 100 for i in range(rows)],
                "post_news_volatility": [abs((i % 5) / 100) for i in range(rows)],
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            features_path = tmp_path / "features.parquet"
            labels_path = tmp_path / "labels.parquet"
            predictions_path = tmp_path / "predictions.parquet"
            metrics_path = tmp_path / "metrics.json"
            models_dir = tmp_path / "models"
            features.to_parquet(features_path, index=False)
            labels.to_parquet(labels_path, index=False)

            metrics = train_models(
                features_path=features_path,
                labels_path=labels_path,
                target="both",
                predictions_path=predictions_path,
                metrics_path=metrics_path,
                models_dir=models_dir,
                validation_mode="walk_forward",
                n_splits=3,
                embargo_days=1,
                min_event_train_rows=5,
            )

            saved_metrics = read_json(metrics_path, {})
            predictions = pd.read_parquet(predictions_path)
            predictions_written = predictions_path.exists()
            model_bundle_written = (models_dir / "model_bundle.joblib").exists()

        self.assertTrue(predictions_written)
        self.assertTrue(model_bundle_written)
        self.assertEqual(metrics["split_selection"]["mode"], "automatic_guarded_80_20")
        self.assertEqual(saved_metrics["split_selection"]["mode"], "automatic_guarded_80_20")
        self.assertEqual(metrics["cross_validation"]["mode"], "walk_forward")
        self.assertGreater(len(metrics["cross_validation"]["folds"]), 0)
        self.assertIn("summary", metrics["cross_validation"])
        self.assertEqual(metrics["horizon_days"], 1)
        self.assertIn("large_move", metrics)
        self.assertIn("brier_score", metrics["direction"])
        self.assertIn("calibration_bins", metrics["direction"])
        self.assertIn("event_gates", metrics)
        self.assertIn("event_type_calibration", metrics)
        self.assertIn("decile_returns", metrics["finance_diagnostics"])
        self.assertIn("monthly_performance", metrics["finance_diagnostics"])
        self.assertIn("event_type_performance", metrics["finance_diagnostics"])
        self.assertIn("long_short_spread_after_costs", metrics["finance_diagnostics"])
        self.assertIn("max_strategy_drawdown", metrics["finance_diagnostics"])
        expected_prediction_columns = {
            "model_scope",
            "event_model_used",
            "event_trade_allowed",
            "large_move_label",
            "predicted_large_move_probability",
            "calibrated_positive_probability",
            "calibrated_direction",
            "position_score",
            "suggested_trade_sign",
            "strategy_net_abnormal_return",
        }
        self.assertTrue(expected_prediction_columns.issubset(set(predictions.columns)))
        self.assertIn("event_specific", set(predictions["model_scope"]))


if __name__ == "__main__":
    unittest.main()
