"""Feature engineering for the PerfectPetClub churn models (PySpark).

The ML notebook (notebooks/ML_churn_model.ipynb) imports these functions, and
tests/test_ml_features.py tests them, so the exact same code is both used and
checked.

Leakage control
---------------
Every behavioural feature is built from the ETL's prediction-point columns
(obs_*, days_since_last_*), which only count events from before each
customer's prediction date. The whole-period columns (num_purchases,
num_sessions, ...) also count events after that date, so they are never used.

Every function uses native Spark column expressions rather than Python UDFs.
Native expressions run inside Spark's JVM engine and can be optimised by
Spark's query planner; a Python UDF has to send every row to a Python worker
and back, which is slower and hides the logic from the optimiser.
"""

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Average number of days in a month (365.25 / 12), used for per-month rates.
DAYS_PER_MONTH: float = 30.44

# Length of one subscription billing cycle in days.
CYCLE_DAYS: int = 30

# Whole-period columns: they count events up to the END of the subscription,
# including the days after the prediction date, so they would leak the outcome.
WHOLE_PERIOD_COLS: list[str] = [
    "num_purchases", "total_spend_gbp", "num_items_ordered", "num_undelivered_orders",
    "avg_star_rating", "num_reviews", "num_crm_interactions", "num_complaints",
    "num_email_contacts", "num_livechat_contacts", "num_telephone_contacts",
    "num_sessions", "logins_per_month", "main_device",
]

# Columns that must never be model features, and why (see notebook section 4).
LEAKAGE_COLS: list[str] = [
    "auto_renew",        # exact copy of the target: churn_label = 1 - auto_renew
    "customer_id",       # identifier, not behaviour
    "subscription_id",   # identifier, not behaviour
    "start_date",        # raw date
    "end_date",          # raw date; for stayers it is a future renewal date
    "prediction_date",   # raw date, only defines the cut-off
    "tenure_days",       # inflated for stayers by the future end_date
    "obs_days",          # reveals the billing-cycle position; replaced by cycles_completed
    "county",            # 26 categories for 221 customers, no designed pattern
] + WHOLE_PERIOD_COLS

# Prediction-point counts converted to per-month rates: {source column: new column}.
RATE_COLS: dict[str, str] = {
    "obs_num_orders": "orders_per_month",
    "obs_num_items": "items_per_month",
    "obs_spend_gbp": "spend_gbp_per_month",
    "obs_num_reviews": "reviews_per_month",
    "obs_num_crm_contacts": "crm_contacts_per_month",
    "obs_num_complaints": "complaints_per_month",
    "obs_num_logins": "sessions_per_month",
    "obs_num_login_days": "login_days_per_month",
}

# "Days since last ..." columns, log-transformed: {source column: new column}.
RECENCY_COLS: dict[str, str] = {
    "days_since_last_login": "log_days_since_last_login",
    "days_since_last_order": "log_days_since_last_order",
    "days_since_last_contact": "log_days_since_last_contact",
}

# Numeric columns used as they are. obs_avg_star_rating can be missing (no
# reviews yet); the model pipeline fills it with the training-set median.
KEEP_AS_IS_COLS: list[str] = [
    "obs_avg_star_rating",
    "nps_recommend",
    "satisfaction_score",
    "online_comparison_freq",
]
IMPUTE_COLS: list[str] = ["obs_avg_star_rating"]

# Categorical feature columns (one-hot encoded later inside the model pipeline).
CATEGORICAL_COLS: list[str] = ["subscription_type_name"]

# Numeric feature columns created in this module plus the ones kept as they are.
NUMERIC_COLS: list[str] = (
    ["cycles_completed"]
    + list(RATE_COLS.values())
    + ["complaint_ratio", "income_k"]
    + list(RECENCY_COLS.values())
    + KEEP_AS_IS_COLS
)


def filter_observed_customers(df: DataFrame, min_days: float = 1.0) -> DataFrame:
    """Keep customers who had already joined at their prediction date.

    Purpose:
        A customer who joined after the prediction date has no history before
        it (obs_days is 0), so there is nothing to base a prediction on.

    Args:
        df: The cleaned dataset with the obs_days column.
        min_days: Minimum number of observed days required.

    Returns:
        The DataFrame without customers observed for fewer than min_days.
    """
    return df.filter(F.col("obs_days") >= min_days)


def add_cycles_completed(df: DataFrame, days_col: str = "obs_days") -> DataFrame:
    """Add cycles_completed: full 30-day billing cycles finished by the prediction date.

    Purpose:
        The raw number of days leaks the outcome. A churner is recorded at the
        end of a billing cycle, so their days-to-end are always a multiple of
        30; a stayer is recorded mid-cycle. Counting whole cycles puts both
        groups on the same scale and removes that giveaway.

    Args:
        df: DataFrame with the observed-days column.
        days_col: Days from the subscription start to the prediction date.

    Returns:
        The DataFrame with a new integer column cycles_completed.
    """
    return df.withColumn("cycles_completed", F.floor(F.col(days_col) / CYCLE_DAYS).cast("int"))


def add_rate_features(
    df: DataFrame,
    rate_cols: dict[str, str] = RATE_COLS,
    days_col: str = "obs_days",
) -> DataFrame:
    """Add a per-month rate for each prediction-point count.

    Purpose:
        A customer of 10 months naturally has more orders than a customer of
        1 month. Dividing by observed months turns counts into behaviour that
        can be compared fairly between new and long-standing customers.

    Args:
        df: DataFrame containing the count columns and days_col.
        rate_cols: Mapping of {count column: name of the new rate column}.
        days_col: Days from the subscription start to the prediction date.

    Returns:
        The DataFrame with one new rate column per entry in rate_cols.
    """
    # Treat less than 1 observed day as 1 day, so a rate is never a division by zero.
    observed_months = F.greatest(F.col(days_col), F.lit(1.0)) / F.lit(DAYS_PER_MONTH)
    for source_col, rate_col in rate_cols.items():
        df = df.withColumn(rate_col, F.col(source_col) / observed_months)
    return df


def add_complaint_ratio(
    df: DataFrame,
    complaints_col: str = "obs_num_complaints",
    contacts_col: str = "obs_num_crm_contacts",
) -> DataFrame:
    """Add complaint_ratio: the share of CRM contacts that were complaints.

    Purpose:
        Two customers with 4 contacts each are very different if one made 4
        complaints and the other made none. The ratio captures that.

    Args:
        df: DataFrame with complaint and contact counts.
        complaints_col: Column with the number of complaints.
        contacts_col: Column with the total number of CRM contacts.

    Returns:
        The DataFrame with complaint_ratio (0 when there were no contacts).
    """
    ratio = F.when(
        F.col(contacts_col) > 0,
        F.col(complaints_col) / F.col(contacts_col),
    ).otherwise(F.lit(0.0))
    return df.withColumn("complaint_ratio", ratio)


def add_recency_features(df: DataFrame, recency_cols: dict[str, str] = RECENCY_COLS) -> DataFrame:
    """Add log-transformed "days since last activity" columns.

    Purpose:
        How long a customer has been quiet is the strongest churn signal in
        this data. The difference between 1 and 5 quiet days matters far more
        than between 21 and 25, and log(1 + days) expresses that: it stretches
        small gaps and compresses large ones.

    Args:
        df: DataFrame with the days_since_last_* columns.
        recency_cols: Mapping of {days column: name of the new log column}.

    Returns:
        The DataFrame with one new log column per entry in recency_cols.
    """
    for source_col, log_col in recency_cols.items():
        df = df.withColumn(log_col, F.log1p(F.col(source_col)))
    return df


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


def build_features(df: DataFrame) -> DataFrame:
    """Run every feature step in order on the cleaned dataset.

    Purpose:
        One call that always applies the steps in the same order. The notebook
        shows the steps one at a time; this is used wherever the whole set is
        needed in one go (for example the lead-time sensitivity analysis).

    Args:
        df: The cleaned customer dataset (output of the ETL).

    Returns:
        The DataFrame with all engineered feature columns added.
    """
    df = filter_observed_customers(df)
    df = add_cycles_completed(df)
    df = add_rate_features(df)
    df = add_complaint_ratio(df)
    df = add_recency_features(df)
    df = add_income_midpoint(df)
    return df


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
        df: DataFrame after the feature steps.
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
