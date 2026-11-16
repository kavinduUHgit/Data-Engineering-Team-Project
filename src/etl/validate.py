"""Validate step — data quality checks on the final per-customer DataFrame.

Each check raises a ``ValueError`` if the assertion fails, so the pipeline
stops immediately rather than silently writing bad data.  Checks are logged
at INFO level so the pipeline log shows what passed.

Quality checks run twice (T12 requirement):
- Once on the raw joined data, before writing.
- Once on the data read back from Parquet, to confirm round-trip integrity.

Typical usage
-------------
    from src.etl.validate import run_all_checks
    run_all_checks(df)
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Minimum number of customers expected in the final dataset.
_MIN_ROWS = 200

# Columns that must never be NULL in the final dataset.
_REQUIRED_NON_NULL_COLUMNS = [
    "customer_id",
    "subscription_id",
    "county",
    "auto_renew",
    "churn_label",
    "subscription_type_name",
    "tenure_days",
]

# PII columns that must NOT appear in the final dataset (GDPR check).
_FORBIDDEN_PII_COLUMNS = [
    "name",
    "email",
    "password_hash",
    "address_line_1",
    "address_line_2",
    "postcode",
    "ip",
    "login",
]

# Minimum set of columns the dataset must contain (T12 schema check).
_EXPECTED_SCHEMA_COLUMNS = {
    # Identifiers
    "customer_id",
    "county",
    "subscription_id",
    # Subscription / T10
    "subscription_type_name",
    "start_date",
    "end_date",
    "auto_renew",
    "tenure_days",
    "churn_label",
    # Sales / T10
    "num_purchases",
    "total_spend_gbp",
    "num_items_ordered",
    "num_undelivered_orders",
    # Reviews / T10
    "avg_star_rating",
    "num_reviews",
    # CRM / T11
    "num_crm_interactions",
    "num_complaints",
    "num_email_contacts",
    "num_livechat_contacts",
    "num_telephone_contacts",
    # Server log / T11
    "num_sessions",
    "logins_per_month",
    "main_device",
    # Survey / T11
    "reported_income",
    "nps_recommend",
    "satisfaction_score",
    "online_comparison_freq",
    # Prediction-point features (leakage control)
    "prediction_date",
    "obs_days",
    "obs_num_orders",
    "obs_num_items",
    "obs_spend_gbp",
    "obs_num_reviews",
    "obs_avg_star_rating",
    "obs_num_crm_contacts",
    "obs_num_complaints",
    "obs_num_logins",
    "obs_num_login_days",
    "days_since_last_login",
    "days_since_last_order",
    "days_since_last_contact",
}

# Expected column dtypes (kind-level check: 'i'=int, 'f'=float, 'O'=object,
# 'M'=datetime64, 'b'=bool). Allows flexible numeric representations (e.g.
# integer counts that may be float due to left-join NaNs before fill).
_EXPECTED_DTYPE_KINDS: dict[str, tuple[str, ...]] = {
    "customer_id":             ("i", "u"),
    "subscription_id":         ("i", "u"),
    "auto_renew":              ("i", "u"),
    "churn_label":             ("i", "u"),
    "tenure_days":             ("i", "u", "f"),
    "num_purchases":           ("i", "u", "f"),
    "total_spend_gbp":         ("f",),
    "num_items_ordered":       ("i", "u", "f"),
    "num_undelivered_orders":  ("i", "u", "f"),
    "avg_star_rating":         ("f", "i"),
    "num_reviews":             ("i", "u", "f"),
    "num_crm_interactions":    ("i", "u", "f"),
    "num_complaints":          ("i", "u", "f"),
    "num_email_contacts":      ("i", "u", "f"),
    "num_livechat_contacts":   ("i", "u", "f"),
    "num_telephone_contacts":  ("i", "u", "f"),
    "num_sessions":            ("i", "u", "f"),
    "logins_per_month":        ("f",),
    "nps_recommend":           ("i", "u"),
    "satisfaction_score":      ("i", "u"),
    "online_comparison_freq":  ("i", "u"),
    "prediction_date":         ("M",),
    "obs_days":                ("f", "i"),
    "obs_num_orders":          ("i", "u"),
    "obs_num_items":           ("i", "u"),
    "obs_spend_gbp":           ("f",),
    "obs_num_reviews":         ("i", "u"),
    "obs_avg_star_rating":     ("f",),
    "obs_num_crm_contacts":    ("i", "u"),
    "obs_num_complaints":      ("i", "u"),
    "obs_num_logins":          ("i", "u"),
    "obs_num_login_days":      ("i", "u"),
    "days_since_last_login":   ("f", "i"),
    "days_since_last_order":   ("f", "i"),
    "days_since_last_contact": ("f", "i"),
}

# Numeric columns with valid value ranges [min, max].
_VALUE_RANGES: dict[str, tuple[float, float]] = {
    "churn_label":             (0, 1),
    "auto_renew":              (0, 1),
    "avg_star_rating":         (0.0, 5.0),
    "nps_recommend":           (0, 10),
    "satisfaction_score":      (0, 10),
    "online_comparison_freq":  (0, 10),
    "total_spend_gbp":         (0.0, 1e6),
    "tenure_days":             (0.0, 3660.0),
    "obs_days":                (0.0, 3660.0),
    "obs_spend_gbp":           (0.0, 1e6),
    "obs_avg_star_rating":     (0.0, 5.0),
    "days_since_last_login":   (0.0, 3660.0),
    "days_since_last_order":   (0.0, 3660.0),
    "days_since_last_contact": (0.0, 3660.0),
}

# A count taken before the prediction date can never exceed the same count
# taken over the whole period: (prediction-point column, whole-period column).
_OBS_VS_TOTAL_COLUMNS = [
    ("obs_num_orders", "num_purchases"),
    ("obs_num_reviews", "num_reviews"),
    ("obs_num_crm_contacts", "num_crm_interactions"),
    ("obs_num_complaints", "num_complaints"),
    ("obs_num_logins", "num_sessions"),
]


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_no_duplicate_customer_ids(df: pd.DataFrame) -> None:
    """Assert every customer_id appears exactly once.

    Raises
    ------
    ValueError
        If any customer_id is duplicated.
    """
    dupes = df["customer_id"].duplicated().sum()
    if dupes:
        raise ValueError(f"Duplicate customer_id found: {dupes} duplicates")
    logger.info("PASS check_no_duplicate_customer_ids (%d unique)", len(df))


def check_minimum_row_count(df: pd.DataFrame, min_rows: int = _MIN_ROWS) -> None:
    """Assert the dataset has at least ``min_rows`` rows.

    Raises
    ------
    ValueError
        If fewer than ``min_rows`` rows are present.
    """
    if len(df) < min_rows:
        raise ValueError(
            f"Dataset has only {len(df)} rows; expected at least {min_rows}"
        )
    logger.info("PASS check_minimum_row_count (%d rows)", len(df))


def check_no_nulls_in_required_columns(df: pd.DataFrame) -> None:
    """Assert required key columns contain no NULL / NaT values.

    Raises
    ------
    ValueError
        If any required column contains NULLs.
    """
    for col in _REQUIRED_NON_NULL_COLUMNS:
        if col not in df.columns:
            continue
        n_null = df[col].isna().sum()
        if n_null:
            raise ValueError(
                f"Required column '{col}' has {n_null} NULL value(s)"
            )
    logger.info("PASS check_no_nulls_in_required_columns")


def check_no_pii_columns(df: pd.DataFrame) -> None:
    """Assert no GDPR-sensitive PII columns are present.

    Raises
    ------
    ValueError
        If any forbidden PII column is found in the DataFrame.
    """
    found = [c for c in _FORBIDDEN_PII_COLUMNS if c in df.columns]
    if found:
        raise ValueError(f"PII columns still present in dataset: {found}")
    logger.info("PASS check_no_pii_columns")


def check_schema(df: pd.DataFrame) -> None:
    """Assert all expected columns are present.

    Raises
    ------
    ValueError
        If any expected column is missing.
    """
    missing = _EXPECTED_SCHEMA_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    logger.info("PASS check_schema (%d columns present)", len(df.columns))


def check_dtypes(df: pd.DataFrame) -> None:
    """Assert key columns have the expected dtype kind.

    Only checks columns that exist and are listed in _EXPECTED_DTYPE_KINDS.

    Raises
    ------
    ValueError
        If a column has an unexpected dtype kind.
    """
    for col, expected_kinds in _EXPECTED_DTYPE_KINDS.items():
        if col not in df.columns:
            continue
        actual_kind = df[col].dtype.kind
        if actual_kind not in expected_kinds:
            raise ValueError(
                f"Column '{col}' has dtype kind '{actual_kind}', "
                f"expected one of {expected_kinds}"
            )
    logger.info("PASS check_dtypes")


def check_value_ranges(df: pd.DataFrame) -> None:
    """Assert numeric columns stay within valid ranges.

    Raises
    ------
    ValueError
        If any value falls outside the expected range.
    """
    for col, (lo, hi) in _VALUE_RANGES.items():
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        col_min, col_max = series.min(), series.max()
        if col_min < lo or col_max > hi:
            raise ValueError(
                f"Column '{col}' has values out of range [{lo}, {hi}]: "
                f"min={col_min}, max={col_max}"
            )
    logger.info("PASS check_value_ranges")


def check_key_matches(df: pd.DataFrame) -> None:
    """Assert cross-source key integrity: subscription_id is never NULL.

    Every customer must have a subscription (the subscription table has 221
    rows matching the customer table 1-to-1).

    Raises
    ------
    ValueError
        If any customer has no matching subscription.
    """
    n_no_sub = df["subscription_id"].isna().sum()
    if n_no_sub:
        raise ValueError(
            f"{n_no_sub} customers have no matching subscription record"
        )
    logger.info("PASS check_key_matches (all customers have subscription)")


def check_churn_label(df: pd.DataFrame) -> None:
    """Assert churn_label is binary (only 0 and 1) and present for all rows.

    Raises
    ------
    ValueError
        If churn_label contains values other than 0 or 1, or has nulls.
    """
    if "churn_label" not in df.columns:
        raise ValueError("'churn_label' column is missing")
    invalid = df[~df["churn_label"].isin([0, 1])]
    if len(invalid):
        raise ValueError(
            f"churn_label contains non-binary values: {invalid['churn_label'].unique()}"
        )
    n_null = df["churn_label"].isna().sum()
    if n_null:
        raise ValueError(f"churn_label has {n_null} NULL value(s)")
    churn_rate = df["churn_label"].mean() * 100
    logger.info(
        "PASS check_churn_label — churn rate: %.1f%% (%d/%d)",
        churn_rate, df["churn_label"].sum(), len(df),
    )


def check_prediction_point_features(df: pd.DataFrame) -> None:
    """Assert the prediction-point features are consistent with the rest of the row.

    Two rules protect the leakage control:
    - ``prediction_date`` is never after the subscription ``end_date``;
    - a count of events before the prediction date never exceeds the count
      of the same events over the whole period.

    Raises
    ------
    ValueError
        If either rule is broken for any customer.
    """
    n_late = (df["prediction_date"] > df["end_date"]).sum()
    if n_late:
        raise ValueError(f"prediction_date is after end_date for {n_late} customer(s)")
    for obs_col, total_col in _OBS_VS_TOTAL_COLUMNS:
        n_bad = (df[obs_col] > df[total_col]).sum()
        if n_bad:
            raise ValueError(
                f"'{obs_col}' exceeds '{total_col}' for {n_bad} customer(s): "
                "a count before the prediction date cannot be larger than the whole-period count"
            )
    logger.info("PASS check_prediction_point_features")


# ---------------------------------------------------------------------------
# Master runner
# ---------------------------------------------------------------------------

def run_all_checks(df: pd.DataFrame) -> None:
    """Run every quality check in sequence; stop on the first failure.

    Parameters
    ----------
    df : pd.DataFrame
        Final per-customer DataFrame (before or after Parquet round-trip).

    Raises
    ------
    ValueError
        On the first failed check.
    """
    logger.info("--- Running data quality checks (%d rows × %d cols) ---",
                len(df), df.shape[1])
    check_no_duplicate_customer_ids(df)
    check_minimum_row_count(df)
    check_no_nulls_in_required_columns(df)
    check_no_pii_columns(df)
    check_schema(df)
    check_dtypes(df)
    check_value_ranges(df)
    check_key_matches(df)
    check_churn_label(df)
    check_prediction_point_features(df)
    logger.info("--- All %d quality checks passed ---", 10)
