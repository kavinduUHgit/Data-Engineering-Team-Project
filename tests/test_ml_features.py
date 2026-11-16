"""Tests for the churn feature functions in src/ml/features.py.

Each test builds a tiny hand-made Spark DataFrame, so the expected answer can
be worked out by hand. Run with:  pytest -q tests/test_ml_features.py
"""

import math

import pytest

# Skip this whole file (instead of failing) on a laptop without PySpark.
pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402

from src.ml import features  # noqa: E402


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
# observed customers and billing cycles
# ---------------------------------------------------------------------------

def test_filter_observed_customers_drops_customers_with_no_history(spark: SparkSession) -> None:
    """A customer who joined after the prediction date (obs_days 0) is removed."""
    df = spark.createDataFrame([(1, 0.0), (2, 0.5), (3, 23.0)], ["customer_id", "obs_days"])
    kept = [r.customer_id for r in features.filter_observed_customers(df).collect()]
    assert kept == [3]


def test_cycles_completed_counts_whole_cycles(spark: SparkSession) -> None:
    """23 days -> 0 cycles, 30 -> 1, 59.9 -> 1, 306.73 -> 10."""
    df = spark.createDataFrame([(1, 23.0), (2, 30.0), (3, 59.9), (4, 306.73)], ["customer_id", "obs_days"])
    result = {r.customer_id: r.cycles_completed for r in features.add_cycles_completed(df).collect()}
    assert result == {1: 0, 2: 1, 3: 1, 4: 10}


def test_cycles_completed_hides_the_multiple_of_30_giveaway(spark: SparkSession) -> None:
    """A churner at exactly 60 days and a stayer at 71.4 days both show 2 cycles."""
    df = spark.createDataFrame([("churner", 60.0), ("stayer", 71.4)], ["who", "obs_days"])
    cycles = {r.cycles_completed for r in features.add_cycles_completed(df).collect()}
    assert cycles == {2}


# ---------------------------------------------------------------------------
# rate features
# ---------------------------------------------------------------------------

def test_rate_features_divide_by_observed_months(spark: SparkSession) -> None:
    """60.88 observed days is exactly 2 months, so 10 orders -> 5 per month."""
    df = spark.createDataFrame([(10, 60.88)], ["obs_num_orders", "obs_days"])
    row = features.add_rate_features(df, rate_cols={"obs_num_orders": "orders_per_month"}).first()
    assert row.orders_per_month == pytest.approx(5.0)


def test_rate_features_handle_zero_observed_days(spark: SparkSession) -> None:
    """0 observed days is treated as 1 day, so the rate is finite, not a division by zero."""
    df = spark.createDataFrame([(2, 0.0)], ["obs_num_orders", "obs_days"])
    row = features.add_rate_features(df, rate_cols={"obs_num_orders": "orders_per_month"}).first()
    assert row.orders_per_month == pytest.approx(2.0 * features.DAYS_PER_MONTH)


def test_complaint_ratio_is_zero_without_contacts(spark: SparkSession) -> None:
    """No CRM contacts gives a ratio of 0; 1 complaint in 4 contacts gives 0.25."""
    df = spark.createDataFrame([(0, 0), (1, 4)], ["obs_num_complaints", "obs_num_crm_contacts"])
    ratios = [r.complaint_ratio for r in features.add_complaint_ratio(df).collect()]
    assert ratios == [0.0, 0.25]


# ---------------------------------------------------------------------------
# recency features
# ---------------------------------------------------------------------------

def test_recency_features_use_log_of_one_plus_days(spark: SparkSession) -> None:
    """0 days -> 0; 9 days -> log(10)."""
    df = spark.createDataFrame([(0.0,), (9.0,)], ["days_since_last_login"])
    result = features.add_recency_features(
        df, recency_cols={"days_since_last_login": "log_days_since_last_login"}
    ).collect()
    assert result[0].log_days_since_last_login == pytest.approx(0.0)
    assert result[1].log_days_since_last_login == pytest.approx(math.log(10))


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


def test_whole_period_columns_and_raw_days_are_treated_as_leakage() -> None:
    """Whole-period totals and the raw day count must be on the leakage list."""
    for col in ["num_sessions", "logins_per_month", "num_purchases", "obs_days", "tenure_days", "auto_renew"]:
        assert col in features.LEAKAGE_COLS


def test_select_model_columns_rejects_leakage(spark: SparkSession) -> None:
    """Passing auto_renew as a feature must fail loudly."""
    df = spark.createDataFrame([(1, 0, 1)], ["customer_id", "churn_label", "auto_renew"])
    with pytest.raises(ValueError, match="Leakage"):
        features.select_model_columns(
            df, "customer_id", "churn_label", numeric_cols=["auto_renew"], categorical_cols=[]
        )
