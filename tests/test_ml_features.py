"""Tests for the churn feature functions in src/ml/features.py.

Each test builds a tiny hand-made Spark DataFrame, so the expected answer can
be worked out by hand. Run with:  pytest -q tests/test_ml_features.py
"""

from datetime import date

import pytest

# Skip this whole file (instead of failing) on a laptop without PySpark.
pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402

from src.ml import features  # noqa: E402

SNAPSHOT = "2026-11-10"


@pytest.fixture(scope="session")
def spark() -> SparkSession:
    """Start one small local SparkSession shared by every test in the run."""
    session = (
        SparkSession.builder.master("local[1]")
        .appName("test_ml_features")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


# ---------------------------------------------------------------------------
# active_days
# ---------------------------------------------------------------------------

def test_active_days_capped_at_snapshot_and_at_least_one(spark: SparkSession) -> None:
    """End dates after the snapshot are capped; same-day subscriptions give 1."""
    df = spark.createDataFrame(
        [
            (1, date(2026, 11, 1), date(2026, 12, 1)),   # future end -> capped: 9
            (2, date(2026, 1, 1), date(2026, 1, 31)),    # past end -> 30
            (3, date(2026, 11, 10), date(2026, 12, 10)), # starts on snapshot -> 0 -> 1
        ],
        ["customer_id", "start_date", "end_date"],
    )
    result = {r.customer_id: r.active_days for r in features.add_active_days(df, SNAPSHOT).collect()}
    assert result == {1: 9, 2: 30, 3: 1}


# ---------------------------------------------------------------------------
# rate features
# ---------------------------------------------------------------------------

def test_rate_features_divide_by_active_months(spark: SparkSession) -> None:
    """60.88 active days is exactly 2 months, so 10 purchases -> 5 per month."""
    df = spark.createDataFrame([(10.0, 60.88)], ["num_purchases", "active_days"])
    row = features.add_rate_features(df, cols=["num_purchases"]).first()
    assert row.num_purchases_per_month == pytest.approx(5.0)


def test_rate_features_handle_zero_active_days(spark: SparkSession) -> None:
    """0 active days is treated as 1 day, so the rate is finite, not a division by zero."""
    df = spark.createDataFrame([(2.0, 0)], ["num_purchases", "active_days"])
    row = features.add_rate_features(df, cols=["num_purchases"]).first()
    assert row.num_purchases_per_month == pytest.approx(2.0 * features.DAYS_PER_MONTH)


def test_complaint_ratio_is_zero_without_interactions(spark: SparkSession) -> None:
    """No CRM contacts gives a ratio of 0; 1 complaint in 4 contacts gives 0.25."""
    df = spark.createDataFrame([(0.0, 0.0), (1.0, 4.0)], ["num_complaints", "num_crm_interactions"])
    ratios = [r.complaint_ratio for r in features.add_complaint_ratio(df).collect()]
    assert ratios == [0.0, 0.25]


# ---------------------------------------------------------------------------
# income band parser
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "band, expected",
    [("26k-30k", 28.0), ("198k-200k+", 199.0), ("not a band", None), (None, None)],
)
def test_parse_income_band(spark: SparkSession, band: str | None, expected: float | None) -> None:
    """Valid bands give their midpoint in £k; bad or missing input gives null."""
    df = spark.createDataFrame([(band,)], "reported_income string")
    value = df.select(features.parse_income_band("reported_income").alias("v")).first().v
    assert value == expected


def test_add_income_midpoint_fills_bad_values_with_median(spark: SparkSession) -> None:
    """A bad band is replaced by the median of the parsed values (28 and 32 -> 28)."""
    df = spark.createDataFrame([("26k-30k",), ("30k-34k",), ("???",)], "reported_income string")
    values = sorted(r.income_k for r in features.add_income_midpoint(df).collect())
    assert None not in values
    assert values == [28.0, 28.0, 32.0]


# ---------------------------------------------------------------------------
# leakage control
# ---------------------------------------------------------------------------

def test_leakage_columns_not_in_feature_lists() -> None:
    """No leakage column, and not the label, may appear among the features."""
    feature_cols = set(features.NUMERIC_COLS + features.CATEGORICAL_COLS)
    assert feature_cols.isdisjoint(features.LEAKAGE_COLS)
    assert "churn_label" not in feature_cols


def test_select_model_columns_rejects_leakage(spark: SparkSession) -> None:
    """Passing auto_renew as a feature must fail loudly."""
    df = spark.createDataFrame([(1, 0, 1)], ["customer_id", "churn_label", "auto_renew"])
    with pytest.raises(ValueError, match="Leakage"):
        features.select_model_columns(
            df, "customer_id", "churn_label", numeric_cols=["auto_renew"], categorical_cols=[]
        )
