"""Feature engineering for the PerfectPetClub churn models (PySpark).

The ML notebook (notebooks/ML_churn_model.ipynb) imports these functions, and
tests/test_ml_features.py tests them, so the exact same code is both used and
checked.

Every function uses native Spark column expressions rather than Python UDFs.
Native expressions run inside Spark's JVM engine and can be optimised by
Spark's query planner; a Python UDF has to send every row to a Python worker
and back, which is slower and hides the logic from the optimiser.
"""

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Average number of days in a month (365.25 / 12). Used to turn "per day" into
# "per month" so the rates are easy to read.
DAYS_PER_MONTH: float = 30.44

# Columns that must never be model features, and why (see notebook section 4).
LEAKAGE_COLS: list[str] = [
    "auto_renew",        # exact copy of the target: churn_label = 1 - auto_renew
    "customer_id",       # identifier, not behaviour
    "subscription_id",   # identifier, not behaviour
    "start_date",        # raw date, only used to derive active_days
    "end_date",          # raw date; for stayers it is a future renewal date
    "tenure_days",       # inflated for stayers by the future end_date
    "county",            # 26 categories for 221 customers, no designed pattern
]

# Count/total columns that are converted to per-month rates. Totals mostly
# measure how long someone has been a customer; rates measure behaviour.
RATE_SOURCE_COLS: list[str] = [
    "num_purchases",
    "total_spend_gbp",
    "num_items_ordered",
    "num_reviews",
    "num_crm_interactions",
    "num_complaints",
    "num_email_contacts",
    "num_livechat_contacts",
    "num_telephone_contacts",
    "num_undelivered_orders",
]

# Count-type columns where a missing value means "no activity", so 0 is correct.
COUNT_COLS: list[str] = RATE_SOURCE_COLS + ["num_sessions"]

# Numeric columns used as they are (already rates or scores).
KEEP_AS_IS_COLS: list[str] = [
    "logins_per_month",
    "avg_star_rating",
    "nps_recommend",
    "satisfaction_score",
    "online_comparison_freq",
]

# Categorical feature columns (one-hot encoded later inside the model pipeline).
CATEGORICAL_COLS: list[str] = ["subscription_type_name", "main_device"]

# Numeric feature columns created in this module plus the ones kept as they are.
NUMERIC_COLS: list[str] = (
    ["active_days"]
    + [f"{c}_per_month" for c in RATE_SOURCE_COLS]
    + ["complaint_ratio", "income_k"]
    + KEEP_AS_IS_COLS
)


def fill_count_nulls(df: DataFrame, cols: list[str] = COUNT_COLS) -> DataFrame:
    """Replace missing values in count-type columns with 0.

    Purpose:
        A missing count means the customer had no records in that source
        (for example no CRM contacts), so 0 is the true value, not a guess.

    Args:
        df: Spark DataFrame containing the count columns.
        cols: The count columns to fill.

    Returns:
        The DataFrame with nulls in those columns replaced by 0.
    """
    present = [c for c in cols if c in df.columns]
    return df.fillna(0, subset=present)


def add_active_days(
    df: DataFrame,
    snapshot_date: str,
    start_col: str = "start_date",
    end_col: str = "end_date",
) -> DataFrame:
    """Add active_days: days from start_date to the earlier of end_date and the snapshot date.

    Purpose:
        For customers who stayed, end_date is their next renewal date, which is
        in the future. Capping it at the snapshot date (the last date in the
        data) measures only time that has actually happened. A minimum of 1 day
        avoids dividing by zero in the rate features.

    Args:
        df: Spark DataFrame with start and end date/timestamp columns.
        snapshot_date: The last date in the data, as "YYYY-MM-DD".
        start_col: Name of the subscription start column.
        end_col: Name of the subscription end column.

    Returns:
        The DataFrame with a new integer column active_days (always >= 1).
    """
    snapshot = F.to_date(F.lit(snapshot_date))
    effective_end = F.least(F.to_date(F.col(end_col)), snapshot)
    active = F.datediff(effective_end, F.to_date(F.col(start_col)))
    return df.withColumn("active_days", F.greatest(active, F.lit(1)))


def add_rate_features(
    df: DataFrame,
    cols: list[str] = RATE_SOURCE_COLS,
    days_col: str = "active_days",
) -> DataFrame:
    """Add a <column>_per_month rate for each count column.

    Purpose:
        A customer of 10 months naturally has more purchases than a customer of
        1 month. Dividing by active months turns totals into behaviour that can
        be compared fairly between new and long-standing customers.

    Args:
        df: Spark DataFrame containing the count columns and days_col.
        cols: Count columns to convert to monthly rates.
        days_col: Column holding the number of active days.

    Returns:
        The DataFrame with one new <column>_per_month column per input column.
    """
    # Treat 0 (or negative) active days as 1 day, matching add_active_days,
    # so a rate can never be a division by zero.
    active_months = F.greatest(F.col(days_col), F.lit(1)) / F.lit(DAYS_PER_MONTH)
    for col in cols:
        df = df.withColumn(f"{col}_per_month", F.col(col) / active_months)
    return df


def add_complaint_ratio(
    df: DataFrame,
    complaints_col: str = "num_complaints",
    interactions_col: str = "num_crm_interactions",
) -> DataFrame:
    """Add complaint_ratio: the share of CRM contacts that were complaints.

    Purpose:
        Two customers with 4 contacts each are very different if one made 4
        complaints and the other made none. The ratio captures that.

    Args:
        df: Spark DataFrame with complaint and interaction counts.
        complaints_col: Column with the number of complaints.
        interactions_col: Column with the total number of CRM contacts.

    Returns:
        The DataFrame with complaint_ratio (0 when there were no contacts).
    """
    ratio = F.when(
        F.col(interactions_col) > 0,
        F.col(complaints_col) / F.col(interactions_col),
    ).otherwise(F.lit(0.0))
    return df.withColumn("complaint_ratio", ratio)


def parse_income_band(col_name: str) -> Column:
    """Build a Spark expression that turns an income band into its midpoint in £k.

    Purpose:
        The survey stores income as text bands such as "26k-30k" or
        "198k-200k+". A model needs a number, and the band order matters, so
        the midpoint keeps that order: "26k-30k" -> 28.0, "198k-200k+" -> 199.0.

    Args:
        col_name: Name of the column holding the income band text.

    Returns:
        A Column expression giving the midpoint as a double, or null when the
        text does not match the "<low>k-<high>k" pattern.
    """
    # Pattern: digits, "k-", digits, "k", optional "+". Anything else gives "".
    pattern = r"^\s*(\d+)k\s*-\s*(\d+)k\+?\s*$"
    low = F.regexp_extract(F.col(col_name), pattern, 1)
    high = F.regexp_extract(F.col(col_name), pattern, 2)
    # regexp_extract returns "" (not null) when there is no match, so turn ""
    # into null explicitly before converting to a number.
    low_num = F.when(low != "", low.cast("double"))
    high_num = F.when(high != "", high.cast("double"))
    return (low_num + high_num) / F.lit(2.0)


def add_income_midpoint(
    df: DataFrame,
    income_col: str = "reported_income",
    fill_value: float | None = None,
) -> DataFrame:
    """Add income_k (midpoint of the income band in £k), filling failures.

    Purpose:
        Applies parse_income_band and makes sure the new column has no nulls.
        Values that could not be parsed are logged and replaced by the median
        of the parsed values (or by fill_value if one is given).

    Args:
        df: Spark DataFrame with the income band column.
        income_col: Name of the income band column.
        fill_value: Value to use for unparseable bands. If None, the median of
            the successfully parsed values is used.

    Returns:
        The DataFrame with a new double column income_k and no nulls in it.
    """
    df = df.withColumn("income_k", parse_income_band(income_col))
    failed = df.filter(F.col("income_k").isNull())
    n_failed = failed.count()
    if n_failed == 0:
        return df

    bad_values = [r[income_col] for r in failed.select(income_col).distinct().collect()]
    if fill_value is None:
        fill_value = df.approxQuantile("income_k", [0.5], 0.0)[0]
    logger.warning(
        "Could not parse %d income band(s) %s; filled with %.1f",
        n_failed, bad_values, fill_value,
    )
    return df.fillna({"income_k": fill_value})


def select_model_columns(
    df: DataFrame,
    id_col: str,
    label_col: str,
    numeric_cols: list[str] = NUMERIC_COLS,
    categorical_cols: list[str] = CATEGORICAL_COLS,
) -> DataFrame:
    """Keep only the id, the label and the approved feature columns.

    Purpose:
        A single place that decides what the model may see. The id is kept so
        predictions can be linked back to customers, but it is never a feature.

    Args:
        df: DataFrame after build_features.
        id_col: Customer identifier column (kept for linking, not a feature).
        label_col: The target column.
        numeric_cols: Numeric feature columns.
        categorical_cols: Categorical feature columns.

    Returns:
        A DataFrame with id_col, label_col and the feature columns only.

    Raises:
        ValueError: If a leakage column is in the feature lists, or a feature
            column is missing from df.
    """
    features = numeric_cols + categorical_cols
    leaked = sorted(set(features) & set(LEAKAGE_COLS + [label_col]))
    if leaked:
        raise ValueError(f"Leakage columns found in the feature list: {leaked}")
    missing = sorted(set(features) - set(df.columns))
    if missing:
        raise ValueError(f"Feature columns missing from the DataFrame: {missing}")
    return df.select(id_col, label_col, *features)
