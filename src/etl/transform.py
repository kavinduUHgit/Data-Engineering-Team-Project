"""Transform step — clean, rename, cast and join all raw DataFrames.

Design principles
-----------------
- Each cleaning rule is a small, named function so it can be unit-tested.
- The functions are chained in ``build_customer_dataset()``, which is the
  only function the notebook needs to call.
- PII columns are dropped as early as possible (GDPR).
- All monetary values are stored in pounds (GBP), never pence.
- Dates are stored as pandas datetime64[ns], not raw strings.

Transformation order
--------------------
1. clean_crm()           — fix typos, parse platform list strings, cast dates
2. clean_server_log()    — map email → customer_id, drop PII (ip, login)
3. clean_survey()        — map email → customer_id, drop PII (email)
4. clean_db_tables()     — convert pence, cast dates, drop PII from customer
5. build_customer_dataset() — aggregate per-customer features and join sources
"""

import re

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 1. CRM cleaning
# ---------------------------------------------------------------------------

def clean_crm(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw CRM interaction DataFrame.

    Rules applied
    -------------
    - Rename ``recieved_datatime`` → ``received_datetime`` (fix typo).
    - Parse ``received_datetime`` to datetime64.
    - Strip the Python-list wrapper from ``platform`` (e.g. ``"['e-mail']"``
      becomes ``"e-mail"``).

    Parameters
    ----------
    df : pd.DataFrame
        Raw CRM DataFrame from ``extract.extract_crm()``.

    Returns
    -------
    pd.DataFrame
        Cleaned CRM DataFrame.
    """
    df = df.copy()

    # Fix column-name typos
    df = df.rename(columns={"recieved_datatime": "received_datetime"})
    logger.info("CRM: renamed 'recieved_datatime' → 'received_datetime'")

    # Parse datetime string to proper datetime
    df["received_datetime"] = pd.to_datetime(df["received_datetime"], errors="coerce")
    n_bad = df["received_datetime"].isna().sum()
    if n_bad:
        logger.warning("CRM: %d rows with unparseable received_datetime", n_bad)
    logger.info("CRM: cast received_datetime to datetime64")

    # Strip list notation from platform column: "['e-mail']" → "e-mail"
    def _strip_list(val: str) -> str:
        # Remove leading [' and trailing ']
        return re.sub(r"^\[\'(.+)\'\]$", r"\1", str(val).strip())

    df["platform"] = df["platform"].apply(_strip_list)
    logger.info("CRM: stripped list notation from 'platform'")

    return df


# ---------------------------------------------------------------------------
# 2. Server log cleaning
# ---------------------------------------------------------------------------

def clean_server_log(
    df: pd.DataFrame,
    customer_df: pd.DataFrame,
) -> pd.DataFrame:
    """Clean the server log and resolve email login to customer_id.

    Rules applied
    -------------
    - Map ``login`` (email) → ``customer_id`` via the customer table.
    - Drop PII columns: ``ip``, ``login``.
    - Parse ``datetime`` to datetime64.
    - Keep ``user_agent`` for feature engineering (device/browser family).

    Parameters
    ----------
    df : pd.DataFrame
        Raw server log DataFrame from ``extract.extract_server_log()``.
    customer_df : pd.DataFrame
        Raw customer table (must have ``id`` and ``email`` columns).

    Returns
    -------
    pd.DataFrame
        Cleaned server log with PII removed.
    """
    df = df.copy()

    # Build email → customer_id lookup from the customer table
    email_to_id: dict[str, int] = customer_df.set_index("email")["id"].to_dict()
    df["customer_id"] = df["login"].map(email_to_id)
    n_unmatched = df["customer_id"].isna().sum()
    if n_unmatched:
        logger.warning(
            "Server log: %d rows could not be matched to a customer_id", n_unmatched
        )
    logger.info("Server log: resolved login emails to customer_id")

    # Drop PII
    df = df.drop(columns=["ip", "login"])
    logger.info("Server log: dropped PII columns 'ip' and 'login'")

    # Parse datetime
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    logger.info("Server log: cast datetime to datetime64")

    return df


# ---------------------------------------------------------------------------
# 3. Survey cleaning
# ---------------------------------------------------------------------------

def clean_survey(
    df: pd.DataFrame,
    customer_df: pd.DataFrame,
) -> pd.DataFrame:
    """Clean the survey DataFrame and resolve email to customer_id.

    Rules applied
    -------------
    - Map ``email`` → ``customer_id`` via the customer table.
    - Drop PII column: ``email``.

    Parameters
    ----------
    df : pd.DataFrame
        Raw survey DataFrame from ``extract.extract_survey()``.
    customer_df : pd.DataFrame
        Raw customer table (must have ``id`` and ``email`` columns).

    Returns
    -------
    pd.DataFrame
        Cleaned survey DataFrame with PII removed.
    """
    df = df.copy()

    email_to_id: dict[str, int] = customer_df.set_index("email")["id"].to_dict()
    df["customer_id"] = df["email"].map(email_to_id)
    n_unmatched = df["customer_id"].isna().sum()
    if n_unmatched:
        logger.warning(
            "Survey: %d rows could not be matched to a customer_id", n_unmatched
        )
    logger.info("Survey: resolved emails to customer_id")

    # Drop PII
    df = df.drop(columns=["email"])
    logger.info("Survey: dropped PII column 'email'")

    return df


# ---------------------------------------------------------------------------
# 4. Database table cleaning
# ---------------------------------------------------------------------------

def clean_customer(df: pd.DataFrame) -> pd.DataFrame:
    """Remove PII columns from the customer table.

    Dropped columns (GDPR)
    ----------------------
    name, email, password_hash, address_line_1, address_line_2, postcode.
    ``county`` is kept (broad geography, low re-identification risk).

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer table.

    Returns
    -------
    pd.DataFrame
        Customer table with PII removed.
    """
    df = df.copy()
    pii_cols = ["name", "email", "password_hash", "address_line_1", "address_line_2", "postcode"]
    df = df.drop(columns=pii_cols)
    logger.info("Customer: dropped PII columns: %s", pii_cols)
    return df


def clean_payment(df: pd.DataFrame) -> pd.DataFrame:
    """Convert payment amount from pence to pounds (GBP).

    Parameters
    ----------
    df : pd.DataFrame
        Raw payment table.

    Returns
    -------
    pd.DataFrame
        Payment table with ``amount_gbp`` column (float) and original ``amount``
        (pence) dropped.
    """
    df = df.copy()
    df["amount_gbp"] = df["amount"] / 100.0
    df = df.drop(columns=["amount"])
    logger.info("Payment: converted pence → pounds; added 'amount_gbp'")
    return df


def clean_product(df: pd.DataFrame) -> pd.DataFrame:
    """Convert product price from pence to pounds (GBP).

    Parameters
    ----------
    df : pd.DataFrame
        Raw product table.

    Returns
    -------
    pd.DataFrame
        Product table with ``price_gbp`` column (float) and original ``price``
        (pence) dropped.
    """
    df = df.copy()
    df["price_gbp"] = df["price"] / 100.0
    df = df.drop(columns=["price"])
    logger.info("Product: converted pence → pounds; added 'price_gbp'")
    return df


def clean_sale(df: pd.DataFrame) -> pd.DataFrame:
    """Cast date columns in the sale table to datetime64.

    ``expected_date`` and ``delivered_date`` may be NULL for subscription orders.
    NaT is used for missing values so comparisons remain valid.

    Parameters
    ----------
    df : pd.DataFrame
        Raw sale table.

    Returns
    -------
    pd.DataFrame
        Sale table with datetime columns properly typed.
    """
    df = df.copy()
    for col in ["order_date", "expected_date", "delivered_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    logger.info("Sale: cast order_date, expected_date, delivered_date to datetime64")
    return df


def clean_subscription(df: pd.DataFrame) -> pd.DataFrame:
    """Cast date columns in the subscription table to datetime64.

    Parameters
    ----------
    df : pd.DataFrame
        Raw subscription table.

    Returns
    -------
    pd.DataFrame
        Subscription table with datetime columns properly typed.
    """
    df = df.copy()
    for col in ["start_date", "end_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    logger.info("Subscription: cast start_date and end_date to datetime64")
    return df


# ---------------------------------------------------------------------------
# 5. Join — build the per-customer dataset
# ---------------------------------------------------------------------------

def build_customer_dataset(
    db: dict[str, pd.DataFrame],
    crm: pd.DataFrame,
    server_log: pd.DataFrame,
    survey: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate and join all sources to produce one row per customer.

    Steps
    -----
    1. Clean each DB table and CSV.
    2. Aggregate per-customer features from sale, payment, product_review,
       server log, and CRM.
    3. Left-join everything onto the base customer table.

    Parameters
    ----------
    db : dict[str, pd.DataFrame]
        Output of ``extract.extract_db()``.
    crm : pd.DataFrame
        Output of ``extract.extract_crm()``.
    server_log : pd.DataFrame
        Output of ``extract.extract_server_log()``.
    survey : pd.DataFrame
        Output of ``extract.extract_survey()``.

    Returns
    -------
    pd.DataFrame
        One row per customer with all engineered features.
        Index is the default integer range; ``customer_id`` is a column.
    """
    logger.info("--- Starting build_customer_dataset ---")

    # --- Clean individual tables ---
    cust = clean_customer(db["customer"])
    pay = clean_payment(db["payment"])
    prod = clean_product(db["product"])
    sale = clean_sale(db["sale"])
    sub = clean_subscription(db["subscription"])
    sub_type = db["subscription_type"].copy()
    sale_prod = db["sale_product"].copy()
    prod_review = db["product_review"].copy()
    prod_cat = db["product_category"].copy()

    crm_clean = clean_crm(crm)
    log_clean = clean_server_log(server_log, db["customer"])
    survey_clean = clean_survey(survey, db["customer"])

    # --- Per-customer aggregations ---

    # Total spend and number of purchases from sale + payment
    sale_pay = sale.merge(pay, left_on="payment_id", right_on="id", suffixes=("_sale", "_pay"))
    spend_agg = (
        sale_pay.groupby("customer_id")
        .agg(
            total_spend_gbp=("amount_gbp", "sum"),
            num_purchases=("id_sale", "count"),
        )
        .reset_index()
    )
    logger.info("Aggregated spend per customer (%d rows)", len(spend_agg))

    # Average star rating per customer
    review_agg = (
        prod_review.groupby("customer_id")
        .agg(avg_star_rating=("star_rating", "mean"), num_reviews=("id", "count"))
        .reset_index()
    )
    logger.info("Aggregated reviews per customer (%d rows)", len(review_agg))

    # CRM interactions count per customer and complaint flag
    crm_agg = (
        crm_clean.groupby("customer_id")
        .agg(
            num_crm_interactions=("received_datetime", "count"),
            num_complaints=("type", lambda x: (x == "complaint").sum()),
        )
        .reset_index()
    )
    logger.info("Aggregated CRM interactions per customer (%d rows)", len(crm_agg))

    # Server log: session count per customer
    log_agg = (
        log_clean.groupby("customer_id")
        .agg(num_sessions=("session_id", "count"))
        .reset_index()
    )
    logger.info("Aggregated server log sessions per customer (%d rows)", len(log_agg))

    # --- Subscription info (1 row per customer already) ---
    # Join subscription type name onto subscription
    sub = sub.merge(
        sub_type[["id", "name"]].rename(columns={"name": "subscription_type_name"}),
        left_on="subscription_type_id",
        right_on="id",
        how="left",
    ).drop(columns=["id_y"] if "id_y" in sub.columns else [])
    # Rename customer link column
    # subscription.id links to customer.subscription_id
    sub = sub.rename(columns={"id": "subscription_id"})

    # --- Build base table (one row per customer) ---
    base = cust.rename(columns={"id": "customer_id"})
    base = base.merge(
        sub[["subscription_id", "start_date", "end_date", "auto_renew", "subscription_type_name"]],
        on="subscription_id",
        how="left",
    )

    # --- Join all aggregated features ---
    for agg_df, label in [
        (spend_agg, "spend"),
        (review_agg, "reviews"),
        (crm_agg, "crm"),
        (log_agg, "server log"),
        (survey_clean, "survey"),
    ]:
        base = base.merge(agg_df, on="customer_id", how="left")
        logger.info("Joined %s features onto base (%d rows)", label, len(base))

    logger.info(
        "--- build_customer_dataset complete: %d rows, %d cols ---",
        len(base),
        base.shape[1],
    )
    return base
