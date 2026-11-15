"""Validate step — data quality checks on the final per-customer DataFrame.

Each check raises a ``ValueError`` if the assertion fails, so the pipeline
stops immediately rather than silently writing bad data.  Checks are also
logged at INFO level so the pipeline log shows what passed.

Typical usage
-------------
    from src.etl.validate import run_all_checks
    run_all_checks(df)
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Minimum number of customers expected in the final dataset.
# Set just below the known count (221) to allow for small data changes.
_MIN_ROWS = 200

# Columns that must never be NULL in the final dataset.
_REQUIRED_COLUMNS = [
    "customer_id",
    "subscription_id",
    "county",
    "auto_renew",
    "subscription_type_name",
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


def check_no_duplicate_customer_ids(df: pd.DataFrame) -> None:
    """Assert that every customer_id appears exactly once.

    Parameters
    ----------
    df : pd.DataFrame
        Final per-customer DataFrame.

    Raises
    ------
    ValueError
        If any customer_id is duplicated.
    """
    dupes = df["customer_id"].duplicated().sum()
    if dupes:
        raise ValueError(f"Duplicate customer_id found: {dupes} duplicates")
    logger.info("PASS check_no_duplicate_customer_ids")


def check_minimum_row_count(df: pd.DataFrame, min_rows: int = _MIN_ROWS) -> None:
    """Assert that the dataset has at least ``min_rows`` rows.

    Parameters
    ----------
    df : pd.DataFrame
        Final per-customer DataFrame.
    min_rows : int
        Minimum acceptable number of rows (default: 200).

    Raises
    ------
    ValueError
        If the dataset has fewer than ``min_rows`` rows.
    """
    if len(df) < min_rows:
        raise ValueError(
            f"Dataset has only {len(df)} rows; expected at least {min_rows}"
        )
    logger.info("PASS check_minimum_row_count (%d rows)", len(df))


def check_no_nulls_in_required_columns(df: pd.DataFrame) -> None:
    """Assert that required columns contain no NULL values.

    Parameters
    ----------
    df : pd.DataFrame
        Final per-customer DataFrame.

    Raises
    ------
    ValueError
        If any required column contains NULLs.
    """
    for col in _REQUIRED_COLUMNS:
        if col not in df.columns:
            # Column missing entirely — caught by schema check
            continue
        n_null = df[col].isna().sum()
        if n_null:
            raise ValueError(
                f"Required column '{col}' has {n_null} NULL value(s)"
            )
    logger.info("PASS check_no_nulls_in_required_columns")


def check_no_pii_columns(df: pd.DataFrame) -> None:
    """Assert that no PII / GDPR-sensitive columns are present.

    Parameters
    ----------
    df : pd.DataFrame
        Final per-customer DataFrame.

    Raises
    ------
    ValueError
        If any forbidden PII column is found.
    """
    found = [c for c in _FORBIDDEN_PII_COLUMNS if c in df.columns]
    if found:
        raise ValueError(f"PII columns still present in dataset: {found}")
    logger.info("PASS check_no_pii_columns")


def check_schema(df: pd.DataFrame) -> None:
    """Assert that the minimum set of expected columns is present.

    Parameters
    ----------
    df : pd.DataFrame
        Final per-customer DataFrame.

    Raises
    ------
    ValueError
        If any expected column is missing.
    """
    expected = {
        "customer_id",
        "county",
        "subscription_id",
        "auto_renew",
        "subscription_type_name",
        "start_date",
        "end_date",
        "total_spend_gbp",
        "num_purchases",
        "reported_income",
        "nps_recommend",
        "satisfaction_score",
    }
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    logger.info("PASS check_schema")


def run_all_checks(df: pd.DataFrame) -> None:
    """Run every quality check in sequence.

    Parameters
    ----------
    df : pd.DataFrame
        Final per-customer DataFrame.

    Raises
    ------
    ValueError
        On the first failed check.
    """
    logger.info("--- Running data quality checks ---")
    check_no_duplicate_customer_ids(df)
    check_minimum_row_count(df)
    check_no_nulls_in_required_columns(df)
    check_no_pii_columns(df)
    check_schema(df)
    logger.info("--- All quality checks passed ---")
