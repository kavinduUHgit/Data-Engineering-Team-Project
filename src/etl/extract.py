"""Extract step — load every raw source into a pandas DataFrame.

Each function reads one source, adds minimal validation (row count logged),
and returns the data unchanged so transformations stay in transform.py.

Sources
-------
- PerfectPetClub.db  (SQLite): customer, payment, product, product_category,
                                product_review, sale, sale_product,
                                subscription, subscription_type
- PerfectPetClub_CRM_report.csv
- PerfectPetClub_server_log.csv
- PerfectPetClub_survey.csv
"""

import sqlite3

import pandas as pd

from src.config import DATA_RAW_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Path constants (derived from the shared config)
_DB_PATH = DATA_RAW_DIR / "PerfectPetClub.db"
_CRM_PATH = DATA_RAW_DIR / "PerfectPetClub_CRM_report.csv"
_SERVER_LOG_PATH = DATA_RAW_DIR / "PerfectPetClub_server_log.csv"
_SURVEY_PATH = DATA_RAW_DIR / "PerfectPetClub_survey.csv"


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def _read_table(conn: sqlite3.Connection, table: str) -> pd.DataFrame:
    """Read a single SQLite table into a DataFrame and log the row count."""
    df = pd.read_sql_query(f"SELECT * FROM {table}", conn)  # noqa: S608
    logger.info("Extracted DB table '%s': %d rows, %d cols", table, len(df), df.shape[1])
    return df


# ---------------------------------------------------------------------------
# Public extract functions
# ---------------------------------------------------------------------------

def extract_db() -> dict[str, pd.DataFrame]:
    """Load all tables from the SQLite database.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys are table names; values are the raw DataFrames.
        Tables returned: customer, payment, product, product_category,
        product_review, sale, sale_product, subscription, subscription_type.
    """
    logger.info("Connecting to SQLite database: %s", _DB_PATH)
    tables = [
        "customer",
        "payment",
        "product",
        "product_category",
        "product_review",
        "sale",
        "sale_product",
        "subscription",
        "subscription_type",
    ]
    with sqlite3.connect(_DB_PATH) as conn:
        db_tables = {t: _read_table(conn, t) for t in tables}
    logger.info("DB extraction complete — %d tables loaded", len(db_tables))
    return db_tables


def extract_crm() -> pd.DataFrame:
    """Load the CRM interaction CSV.

    Returns
    -------
    pd.DataFrame
        Raw CRM data with columns: customer_id, recieved_datatime, platform, type.
        Note: column-name typos are intentionally preserved here and corrected
        in transform.py so the fix is logged and testable.
    """
    logger.info("Reading CRM CSV: %s", _CRM_PATH)
    df = pd.read_csv(_CRM_PATH)
    logger.info("CRM extract: %d rows, %d cols", len(df), df.shape[1])
    return df


def extract_server_log() -> pd.DataFrame:
    """Load the web-server event log CSV.

    Returns
    -------
    pd.DataFrame
        Raw server log with columns: datetime, session_id, ip, login, user_agent.
        ~67k rows. PII columns (ip, login) are dropped in transform.py after the
        email → customer_id mapping is applied.
    """
    logger.info("Reading server log CSV: %s", _SERVER_LOG_PATH)
    df = pd.read_csv(_SERVER_LOG_PATH)
    logger.info("Server log extract: %d rows, %d cols", len(df), df.shape[1])
    return df


def extract_survey() -> pd.DataFrame:
    """Load the customer survey CSV.

    Returns
    -------
    pd.DataFrame
        Raw survey data with columns: email, reported_income, nps_recommend,
        satisfaction_score, online_comparison_freq.
        221 rows — one per customer.  The email join key is resolved to
        customer_id in transform.py and then dropped.
    """
    logger.info("Reading survey CSV: %s", _SURVEY_PATH)
    df = pd.read_csv(_SURVEY_PATH)
    logger.info("Survey extract: %d rows, %d cols", len(df), df.shape[1])
    return df
