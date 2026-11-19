"""Functions to load all four raw data sources into pandas DataFrames.

Nothing is modified here - cleaning and joining is done in transform.py.
Keeping extract separate makes it easier to test and re-run individual sources.

Data sources:
  - PerfectPetClub.db (SQLite, 9 tables)
  - PerfectPetClub_CRM_report.csv
  - PerfectPetClub_server_log.csv
  - PerfectPetClub_survey.csv
"""

import sqlite3

import pandas as pd

from src.config import DATA_RAW_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

_DB_PATH = DATA_RAW_DIR / "PerfectPetClub.db"
_CRM_PATH = DATA_RAW_DIR / "PerfectPetClub_CRM_report.csv"
_SERVER_LOG_PATH = DATA_RAW_DIR / "PerfectPetClub_server_log.csv"
_SURVEY_PATH = DATA_RAW_DIR / "PerfectPetClub_survey.csv"


def _read_table(conn: sqlite3.Connection, table: str) -> pd.DataFrame:
    """Read one SQLite table into a DataFrame."""
    df = pd.read_sql_query(f"SELECT * FROM {table}", conn)  # noqa: S608
    logger.info("Table '%s': %d rows", table, len(df))
    return df


def extract_db() -> dict[str, pd.DataFrame]:
    """Load all tables from the SQLite database and return them as a dict."""
    logger.info("Opening database: %s", _DB_PATH)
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
    logger.info("Done - loaded %d tables from DB", len(db_tables))
    return db_tables


def extract_crm() -> pd.DataFrame:
    """Load the CRM CSV. Column name typos are kept as-is and fixed later in transform.py."""
    logger.info("Reading CRM file: %s", _CRM_PATH)
    df = pd.read_csv(_CRM_PATH)
    logger.info("CRM: %d rows", len(df))
    return df


def extract_server_log() -> pd.DataFrame:
    """Load the server log CSV (~67k rows). PII columns are dropped in transform.py."""
    logger.info("Reading server log: %s", _SERVER_LOG_PATH)
    df = pd.read_csv(_SERVER_LOG_PATH)
    logger.info("Server log: %d rows", len(df))
    return df


def extract_survey() -> pd.DataFrame:
    """Load the survey CSV. The email column is used to join to customer_id in transform.py."""
    logger.info("Reading survey: %s", _SURVEY_PATH)
    df = pd.read_csv(_SURVEY_PATH)
    logger.info("Survey: %d rows", len(df))
    return df
