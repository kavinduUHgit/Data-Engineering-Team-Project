"""Transform step — clean, rename, cast and join all raw DataFrames.

Design principles
-----------------
- Each cleaning rule is a small, named function so it can be unit-tested
  independently with tiny inline DataFrames (no file I/O needed in tests).
- The functions are chained in ``build_customer_dataset()``, which is the
  only function the notebook needs to call.
- PII columns are dropped as early as possible (GDPR).
- All monetary values are stored in pounds (GBP), never pence.
- Dates are stored as pandas datetime64[ns], not raw strings.
- User-agent strings are parsed to a simple ``device_type`` category so the
  raw, potentially identifying string is not kept.

T09 cleaning rules implemented
-------------------------------
1.  CRM — rename ``recieved_datatime`` → ``received_datetime`` (fix typo).
2.  CRM — strip Python-list notation from ``platform`` (``"['e-mail']"``
    → ``"e-mail"``).
3.  CRM — cast ``received_datetime`` to datetime64 (mixed-format safe).
4.  Server log — parse ``user_agent`` to ``device_type`` (Mobile / Desktop /
    Tablet / Bot / Other).
5.  Server log — map ``login`` email → ``customer_id``; drop ``login`` (PII).
6.  Server log — drop ``ip`` (PII).
7.  Server log — cast ``datetime`` to datetime64.
8.  Survey — map ``email`` → ``customer_id``; drop ``email`` (PII).
9.  Customer table — drop PII: name, email, password_hash, address_line_1,
    address_line_2, postcode.
10. Payment table — convert ``amount`` pence → pounds (``amount_gbp``);
    drop original ``amount``.
11. Product table — convert ``price`` pence → pounds (``price_gbp``);
    drop original ``price``.
12. Sale table — cast ``order_date``, ``expected_date``, ``delivered_date``
    to datetime64 (NaT for missing values).
13. Subscription table — cast ``start_date``, ``end_date`` to datetime64.
14. Missing-value strategy — numeric feature columns filled with 0 for
    customers who have no CRM / review / session records (left-join NaNs).
15. Leakage control — prediction-point features (``prediction_date``,
    ``obs_*``, ``days_since_last_*``) use only events from before each
    customer's prediction date, ``PREDICTION_LEAD_DAYS`` before the outcome.
"""

import re

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _strip_platform_list(val: str) -> str:
    """Strip Python-list notation from a platform string.

    Examples
    --------
    >>> _strip_platform_list("['e-mail']")
    'e-mail'
    >>> _strip_platform_list("['live-chat']")
    'live-chat'
    >>> _strip_platform_list("telephone")   # already clean
    'telephone'
    """
    cleaned = re.sub(r"^\[\'(.+)\'\]$", r"\1", str(val).strip())
    return cleaned


def _parse_device_type(user_agent: str) -> str:
    """Categorise a raw HTTP user-agent string into a broad device type.

    Categories
    ----------
    Mobile   — smartphones (Android, iPhone, Windows Phone, BlackBerry).
    Tablet   — tablets (iPad, Android tablet).
    Bot      — crawlers, bots and automated agents.
    Desktop  — everything else with a browser UA.
    Other    — blank or completely unrecognised strings.

    Parameters
    ----------
    user_agent : str
        Raw user-agent string from the server log.

    Returns
    -------
    str
        One of: ``"Mobile"``, ``"Tablet"``, ``"Bot"``, ``"Desktop"``,
        ``"Other"``.

    Examples
    --------
    >>> _parse_device_type("Mozilla/5.0 (Mobile; Android ...)")
    'Mobile'
    >>> _parse_device_type("Mozilla/5.0 (Desktop/Laptop; Windows ...)")
    'Desktop'
    >>> _parse_device_type("Googlebot/2.1")
    'Bot'
    """
    if not user_agent or pd.isna(user_agent):
        return "Other"
    ua = str(user_agent).lower()

    bot_patterns = ["bot", "crawl", "spider", "slurp", "wget", "curl", "python"]
    if any(p in ua for p in bot_patterns):
        return "Bot"

    tablet_patterns = ["ipad", "tablet"]
    if any(p in ua for p in tablet_patterns):
        return "Tablet"

    mobile_patterns = ["mobile", "android", "iphone", "windows phone", "blackberry"]
    if any(p in ua for p in mobile_patterns):
        return "Mobile"

    desktop_patterns = ["mozilla", "chrome", "safari", "firefox", "edge", "desktop"]
    if any(p in ua for p in desktop_patterns):
        return "Desktop"

    return "Other"


# ---------------------------------------------------------------------------
# 1. CRM cleaning
# ---------------------------------------------------------------------------

def clean_crm(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw CRM interaction DataFrame.

    T09 rules
    ---------
    - Rename ``recieved_datatime`` → ``received_datetime`` (fix both typos).
    - Cast ``received_datetime`` to datetime64 (mixed-format safe via
      ``errors='coerce'``).
    - Strip Python-list notation from ``platform`` (e.g. ``"['e-mail']"``
      → ``"e-mail"``).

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

    # T09 rule 1: fix column-name typos
    df = df.rename(columns={"recieved_datatime": "received_datetime"})
    logger.info("CRM: renamed 'recieved_datatime' → 'received_datetime'")

    # T09 rule 3: parse mixed-format datetime strings
    df["received_datetime"] = pd.to_datetime(df["received_datetime"], errors="coerce")
    n_bad = df["received_datetime"].isna().sum()
    if n_bad:
        logger.warning("CRM: %d rows with unparseable received_datetime set to NaT", n_bad)
    logger.info("CRM: cast received_datetime to datetime64")

    # T09 rule 2: strip list notation from platform
    df["platform"] = df["platform"].apply(_strip_platform_list)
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

    T09 rules
    ---------
    - Parse ``user_agent`` → ``device_type`` (Mobile/Tablet/Bot/Desktop/Other).
    - Map ``login`` (email) → ``customer_id`` via the customer table.
    - Drop PII: ``ip``, ``login``.
    - Cast ``datetime`` to datetime64.

    Parameters
    ----------
    df : pd.DataFrame
        Raw server log DataFrame from ``extract.extract_server_log()``.
    customer_df : pd.DataFrame
        Raw customer table (must have ``id`` and ``email`` columns).

    Returns
    -------
    pd.DataFrame
        Cleaned server log with PII removed and device_type added.
    """
    df = df.copy()

    # T09 rule 4: parse user_agent → device_type (before dropping)
    df["device_type"] = df["user_agent"].apply(_parse_device_type)
    df = df.drop(columns=["user_agent"])
    logger.info("CRM: parsed user_agent → device_type; dropped raw user_agent")

    # T09 rule 5: resolve login email → customer_id
    email_to_id: dict[str, int] = customer_df.set_index("email")["id"].to_dict()
    df["customer_id"] = df["login"].map(email_to_id)
    n_unmatched = df["customer_id"].isna().sum()
    if n_unmatched:
        logger.warning(
            "Server log: %d rows could not be matched to a customer_id", n_unmatched
        )
    logger.info("Server log: resolved login emails to customer_id")

    # T09 rule 5 & 6: drop PII columns
    df = df.drop(columns=["ip", "login"])
    logger.info("Server log: dropped PII columns 'ip' and 'login'")

    # T09 rule 7: parse datetime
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

    T09 rules
    ---------
    - Map ``email`` → ``customer_id`` via the customer table.
    - Drop PII: ``email``.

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

    # T09 rule 8: resolve email → customer_id
    email_to_id: dict[str, int] = customer_df.set_index("email")["id"].to_dict()
    df["customer_id"] = df["email"].map(email_to_id)
    n_unmatched = df["customer_id"].isna().sum()
    if n_unmatched:
        logger.warning(
            "Survey: %d rows could not be matched to a customer_id", n_unmatched
        )
    logger.info("Survey: resolved emails to customer_id")

    # T09 rule 8: drop PII
    df = df.drop(columns=["email"])
    logger.info("Survey: dropped PII column 'email'")

    return df


# ---------------------------------------------------------------------------
# 4. Database table cleaning
# ---------------------------------------------------------------------------

def clean_customer(df: pd.DataFrame) -> pd.DataFrame:
    """Remove PII columns from the customer table (T09 rule 9).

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
    pii_cols = [
        "name", "email", "password_hash",
        "address_line_1", "address_line_2", "postcode",
    ]
    df = df.drop(columns=pii_cols)
    logger.info("Customer: dropped PII columns: %s", pii_cols)
    return df


def clean_payment(df: pd.DataFrame) -> pd.DataFrame:
    """Convert payment amount from pence to pounds (T09 rule 10).

    Parameters
    ----------
    df : pd.DataFrame
        Raw payment table (``amount`` column in pence as int64).

    Returns
    -------
    pd.DataFrame
        Payment table with ``amount_gbp`` (float64, pounds) and ``amount``
        (pence) dropped.
    """
    df = df.copy()
    df["amount_gbp"] = (df["amount"] / 100.0).round(2)
    df = df.drop(columns=["amount"])
    logger.info("Payment: converted pence → pounds (÷100); added 'amount_gbp'")
    return df


def clean_product(df: pd.DataFrame) -> pd.DataFrame:
    """Convert product price from pence to pounds (T09 rule 11).

    Parameters
    ----------
    df : pd.DataFrame
        Raw product table (``price`` column in pence as int64).

    Returns
    -------
    pd.DataFrame
        Product table with ``price_gbp`` (float64, pounds) and ``price``
        (pence) dropped.
    """
    df = df.copy()
    df["price_gbp"] = (df["price"] / 100.0).round(2)
    df = df.drop(columns=["price"])
    logger.info("Product: converted pence → pounds (÷100); added 'price_gbp'")
    return df


def clean_sale(df: pd.DataFrame) -> pd.DataFrame:
    """Cast date columns in the sale table to datetime64 (T09 rule 12).

    ``expected_date`` and ``delivered_date`` may be NULL for subscription
    orders; NaT is used so comparisons remain valid.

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
    logger.info("Sale: cast order_date, expected_date, delivered_date → datetime64")
    return df


def clean_subscription(df: pd.DataFrame) -> pd.DataFrame:
    """Cast date columns in the subscription table to datetime64 (T09 rule 13).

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
    logger.info("Subscription: cast start_date and end_date → datetime64")
    return df


# ---------------------------------------------------------------------------
# 5. Join — build the per-customer dataset
# ---------------------------------------------------------------------------

# Numeric feature columns that should be 0 when a customer has no records
# (left-join NaNs filled with 0 — T09 rule 14)
_FILLZERO_COLS = [
    "total_spend_gbp",
    "num_purchases",
    "num_items_ordered",
    "num_undelivered_orders",
    "avg_star_rating",
    "num_reviews",
    "num_crm_interactions",
    "num_complaints",
    "num_sessions",
    "logins_per_month",
    "num_email_contacts",
    "num_livechat_contacts",
    "num_telephone_contacts",
]

# Leakage control: how many days BEFORE the outcome a prediction must be made.
# The prediction-point columns (prediction_date, obs_*, days_since_last_*) use
# only events from before the prediction date, which is midnight at the start
# of the day  min(end_date, snapshot) - this many days.
# 3 days leaves time to send a retention offer before the subscription ends;
# a longer lead time gives more notice but a less accurate model (the ML
# notebook measures this trade-off).
# The original whole-period columns (num_purchases, num_sessions, ...) are not
# affected by this setting: they still count every event.
PREDICTION_LEAD_DAYS = 3

_SECONDS_PER_DAY = 86400.0

# Columns added by build_prediction_point_features(), in output order.
PREDICTION_POINT_COLUMNS = [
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
]


def find_snapshot_date(
    sale: pd.DataFrame,
    crm: pd.DataFrame,
    server_log: pd.DataFrame,
) -> pd.Timestamp:
    """Return the snapshot date: the latest event recorded in any source.

    Nothing is known about customers after this moment, so it is the latest
    possible reference date for customers whose subscription is still running.

    Parameters
    ----------
    sale : pd.DataFrame
        Cleaned sale table (``order_date`` as datetime64).
    crm : pd.DataFrame
        Cleaned CRM table (``received_datetime`` as datetime64).
    server_log : pd.DataFrame
        Cleaned server log (``datetime`` as datetime64).

    Returns
    -------
    pd.Timestamp
        The most recent order, CRM contact or login in the data.
    """
    return max(
        sale["order_date"].max(),
        crm["received_datetime"].max(),
        server_log["datetime"].max(),
    )


def _events_before_prediction(
    events: pd.DataFrame,
    time_col: str,
    points: pd.DataFrame,
) -> pd.DataFrame:
    """Keep only the events that happened before each customer's prediction date.

    Parameters
    ----------
    events : pd.DataFrame
        Event table with ``customer_id`` and a datetime column.
    time_col : str
        Name of the datetime column in ``events``.
    points : pd.DataFrame
        One row per customer with ``customer_id`` and ``prediction_date``.

    Returns
    -------
    pd.DataFrame
        The rows of ``events`` dated strictly before the prediction date.
    """
    merged = events.merge(points[["customer_id", "prediction_date"]], on="customer_id")
    return merged[merged[time_col] < merged["prediction_date"]]


def build_prediction_point_features(
    customers: pd.DataFrame,
    sale: pd.DataFrame,
    pay: pd.DataFrame,
    sale_prod: pd.DataFrame,
    prod_review: pd.DataFrame,
    crm: pd.DataFrame,
    server_log: pd.DataFrame,
    lead_days: int = PREDICTION_LEAD_DAYS,
) -> pd.DataFrame:
    """Build features that use only events before each customer's prediction date.

    Why this exists (leakage control)
    ---------------------------------
    A churn model is only useful if it predicts *before* the customer leaves.
    Each customer gets a prediction date::

        reference date  = end_date, or the snapshot date if the subscription is still running
        prediction_date = midnight at the start of the day (reference date - lead_days)

    Every column built here counts only events before ``prediction_date``, so
    a model trained on them predicts at least ``lead_days`` ahead.

    The cut is always at midnight so every customer is treated the same way.
    Customers mostly log in during the evening: cutting one customer at 17:00
    and another at 23:00 would make the first look a day quieter for no real
    reason.

    Columns returned
    ----------------
    - prediction_date          : the cut-off described above
    - obs_days                 : days from start_date to prediction_date (0 if the
                                 customer joined after it)
    - obs_num_orders           : product orders (subscription renewal payments are
                                 excluded: they follow the billing cycle, not behaviour)
    - obs_num_items            : units in those orders
    - obs_spend_gbp            : amount paid for those orders, in £
    - obs_num_reviews          : reviews of those orders
    - obs_avg_star_rating      : mean star rating of those reviews (NaN if none)
    - obs_num_crm_contacts     : CRM contacts
    - obs_num_complaints       : CRM contacts of type 'complaint'
    - obs_num_logins           : website sessions
    - obs_num_login_days       : distinct calendar days with at least one session
    - days_since_last_login    : days between the last session and prediction_date
    - days_since_last_order    : same, for the last product order
    - days_since_last_contact  : same, for the last CRM contact

    A customer who never logged in / ordered / made contact before the
    prediction date gets ``obs_days`` (days since joining) for that
    ``days_since_last_*`` column, so the columns contain no missing values.

    Parameters
    ----------
    customers : pd.DataFrame
        One row per customer with ``customer_id``, ``start_date``, ``end_date``.
    sale : pd.DataFrame
        Cleaned sale table.
    pay : pd.DataFrame
        Cleaned payment table (``amount_gbp``).
    sale_prod : pd.DataFrame
        sale_product table (``sale_id``, ``quantity``).
    prod_review : pd.DataFrame
        product_review table (``sale_id``, ``star_rating``, ``customer_id``).
    crm : pd.DataFrame
        Cleaned CRM table.
    server_log : pd.DataFrame
        Cleaned server log (with ``customer_id``).
    lead_days : int
        Minimum number of days between the prediction date and the reference date.

    Returns
    -------
    pd.DataFrame
        One row per customer: ``customer_id`` plus PREDICTION_POINT_COLUMNS.
    """
    snapshot = find_snapshot_date(sale, crm, server_log)

    points = customers[["customer_id", "start_date", "end_date"]].copy()
    # A subscription that has not ended yet is only observed up to the snapshot.
    reference_date = points["end_date"].clip(upper=snapshot)
    # normalize() moves the time to 00:00, so the cut is at midnight for everyone.
    points["prediction_date"] = (reference_date - pd.Timedelta(days=lead_days)).dt.normalize()
    obs_days = (points["prediction_date"] - points["start_date"]).dt.total_seconds() / _SECONDS_PER_DAY
    points["obs_days"] = obs_days.clip(lower=0).round(2)

    # Product orders only: a renewal payment has no expected_date.
    orders = sale[sale["expected_date"].notna()].merge(
        pay[["id", "amount_gbp"]], left_on="payment_id", right_on="id", suffixes=("", "_pay")
    )
    items_per_sale = sale_prod.groupby("sale_id")["quantity"].sum().rename("n_items")
    orders = orders.merge(items_per_sale, left_on="id", right_index=True, how="left")
    # A review has no date of its own, so it is dated by the order it belongs to.
    reviews = prod_review.merge(
        orders[["id", "order_date"]], left_on="sale_id", right_on="id", suffixes=("", "_sale")
    )

    orders = _events_before_prediction(orders, "order_date", points)
    reviews = _events_before_prediction(reviews, "order_date", points)
    contacts = _events_before_prediction(crm, "received_datetime", points)
    logins = _events_before_prediction(server_log, "datetime", points)
    logins = logins.assign(login_day=logins["datetime"].dt.normalize())

    counts = pd.DataFrame({
        "obs_num_orders": orders.groupby("customer_id").size(),
        "obs_num_items": orders.groupby("customer_id")["n_items"].sum(),
        "obs_spend_gbp": orders.groupby("customer_id")["amount_gbp"].sum().round(2),
        "obs_num_reviews": reviews.groupby("customer_id").size(),
        "obs_num_crm_contacts": contacts.groupby("customer_id").size(),
        "obs_num_complaints": (contacts["type"] == "complaint").groupby(contacts["customer_id"]).sum(),
        "obs_num_logins": logins.groupby("customer_id").size(),
        "obs_num_login_days": logins.groupby("customer_id")["login_day"].nunique(),
    })
    features = points.set_index("customer_id").join(counts)
    # No events before the prediction date means a count of 0, not "unknown".
    for col in counts.columns:
        features[col] = features[col].fillna(0)
        if col != "obs_spend_gbp":
            features[col] = features[col].astype("int64")

    # Unlike a count, an average of nothing is genuinely unknown, so it stays NaN.
    features["obs_avg_star_rating"] = reviews.groupby("customer_id")["star_rating"].mean().round(2)

    last_events = {
        "days_since_last_login": logins.groupby("customer_id")["datetime"].max(),
        "days_since_last_order": orders.groupby("customer_id")["order_date"].max(),
        "days_since_last_contact": contacts.groupby("customer_id")["received_datetime"].max(),
    }
    for col, last_event in last_events.items():
        gap = (features["prediction_date"] - last_event.reindex(features.index)).dt.total_seconds()
        # Never active before the prediction date -> days since the customer joined.
        features[col] = (gap / _SECONDS_PER_DAY).fillna(features["obs_days"]).round(2)

    logger.info(
        "Prediction-point features: lead time %d days, snapshot %s, %d customers",
        lead_days, snapshot, len(features),
    )
    return features.reset_index()[["customer_id"] + PREDICTION_POINT_COLUMNS]


def build_customer_dataset(
    db: dict[str, pd.DataFrame],
    crm: pd.DataFrame,
    server_log: pd.DataFrame,
    survey: pd.DataFrame,
    lead_days: int = PREDICTION_LEAD_DAYS,
) -> pd.DataFrame:
    """Aggregate and join all sources to produce one row per customer.

    Features built (T10 + T11)
    --------------------------
    T10 — sales, subscription, reviews + churn label:
      - tenure_days       : days from subscription start_date to end_date
      - num_purchases     : total number of orders placed
      - total_spend_gbp   : total amount paid in £
      - num_items_ordered : total units across all sale_product line items
      - num_undelivered_orders : orders where delivered_date is NaT
      - avg_star_rating   : mean product review rating (0 if no reviews)
      - num_reviews       : number of reviews left
      - subscription_type_name : Premium / Basic / SuperSaver
      - churn_label       : 1 if auto_renew == 0, else 0

    T11 — CRM contacts, server-log logins, survey answers:
      - num_crm_interactions  : total CRM contacts
      - num_complaints        : CRM contacts of type 'complaint'
      - num_email_contacts    : CRM contacts via e-mail channel
      - num_livechat_contacts : CRM contacts via live-chat channel
      - num_telephone_contacts: CRM contacts via telephone channel
      - num_sessions          : total web-server sessions
      - logins_per_month      : avg sessions per calendar month active
      - main_device           : most frequent device_type (Mobile/Desktop/…)
      - reported_income       : survey income bracket
      - nps_recommend         : NPS score 0–10
      - satisfaction_score    : satisfaction 0–10
      - online_comparison_freq: online shopping comparison 0–10

    The T10/T11 features above count every event in the data. For leakage
    control, the dataset also carries prediction-point features (see
    ``build_prediction_point_features``) that use only events from before
    each customer's ``prediction_date``.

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
    lead_days : int
        Days between each customer's prediction date and their reference
        date (end_date, or the snapshot if the subscription is still running).

    Returns
    -------
    pd.DataFrame
        One row per customer (221 rows) with all engineered features.
        ``customer_id`` is a column; index is the default integer range.
    """
    logger.info("--- Starting build_customer_dataset ---")

    # --- Clean individual tables (T09 rules) ---
    cust = clean_customer(db["customer"])
    pay = clean_payment(db["payment"])
    sale = clean_sale(db["sale"])
    sub = clean_subscription(db["subscription"])
    sub_type = db["subscription_type"].copy()
    prod_review = db["product_review"].copy()
    sale_prod = db["sale_product"].copy()

    crm_clean = clean_crm(crm)
    log_clean = clean_server_log(server_log, db["customer"])
    survey_clean = clean_survey(survey, db["customer"])

    # ------------------------------------------------------------------ #
    # T10 — sales, subscription, reviews + churn label                    #
    # ------------------------------------------------------------------ #

    # -- Subscription info (1 row per customer) --
    sub = sub.merge(
        sub_type[["id", "name"]].rename(columns={"name": "subscription_type_name"}),
        left_on="subscription_type_id",
        right_on="id",
        how="left",
    )
    sub = sub.drop(columns=["id_y"], errors="ignore")
    sub = sub.rename(columns={"id_x": "subscription_id"})
    if "subscription_id" not in sub.columns:
        sub = sub.rename(columns={"id": "subscription_id"})

    # tenure_days: days between start_date and end_date
    sub["tenure_days"] = (sub["end_date"] - sub["start_date"]).dt.days

    # churn_label: 1 if auto_renew == 0 (customer did NOT renew = churned)
    # We use auto_renew directly — it reflects the customer's decision at
    # subscription end_date, so no future leakage.
    sub["churn_label"] = (sub["auto_renew"] == 0).astype(int)
    logger.info(
        "Churn label: %d churned / %d retained",
        sub["churn_label"].sum(),
        (sub["churn_label"] == 0).sum(),
    )

    # -- Spend, purchase count, items ordered --
    sale_pay = sale.merge(pay, left_on="payment_id", right_on="id", suffixes=("_sale", "_pay"))

    # Join sale_product to get item counts (apply leakage window: before end_date)
    sale_items = sale.merge(sale_prod, left_on="id", right_on="sale_id", how="left")

    spend_agg = (
        sale_pay.groupby("customer_id")
        .agg(
            total_spend_gbp=("amount_gbp", "sum"),
            num_purchases=("id_sale", "count"),
        )
        .reset_index()
    )
    spend_agg["total_spend_gbp"] = spend_agg["total_spend_gbp"].round(2)

    items_agg = (
        sale_items.groupby("customer_id")
        .agg(num_items_ordered=("quantity", "sum"))
        .reset_index()
    )

    # Undelivered orders: delivered_date is NaT AND expected_date is not NaT
    # (excludes subscription-only rows which never have an expected_date)
    undelivered = sale[sale["expected_date"].notna() & sale["delivered_date"].isna()]
    undelivered_agg = (
        undelivered.groupby("customer_id")
        .size()
        .reset_index(name="num_undelivered_orders")
    )

    logger.info("Aggregated T10 spend/items/undelivered per customer")

    # -- Product reviews --
    review_agg = (
        prod_review.groupby("customer_id")
        .agg(
            avg_star_rating=("star_rating", "mean"),
            num_reviews=("id", "count"),
        )
        .reset_index()
    )
    review_agg["avg_star_rating"] = review_agg["avg_star_rating"].round(2)
    logger.info("Aggregated T10 reviews per customer (%d rows)", len(review_agg))

    # ------------------------------------------------------------------ #
    # T11 — CRM contacts, server-log logins, survey answers               #
    # ------------------------------------------------------------------ #

    # CRM: total interactions, complaints, and breakdown by platform/channel
    crm_agg = (
        crm_clean.groupby("customer_id")
        .agg(
            num_crm_interactions=("received_datetime", "count"),
            num_complaints=("type", lambda x: (x == "complaint").sum()),
            num_email_contacts=("platform", lambda x: (x == "e-mail").sum()),
            num_livechat_contacts=("platform", lambda x: (x == "live-chat").sum()),
            num_telephone_contacts=("platform", lambda x: (x == "telephone").sum()),
        )
        .reset_index()
    )
    logger.info("Aggregated T11 CRM contacts per customer (%d rows)", len(crm_agg))

    # Server log: session count, logins per month, main device type
    # logins_per_month = sessions / number of distinct calendar months active
    log_clean["year_month"] = log_clean["datetime"].dt.to_period("M")
    months_active = (
        log_clean.groupby("customer_id")["year_month"]
        .nunique()
        .reset_index(name="active_months")
    )
    log_agg = (
        log_clean.groupby("customer_id")
        .agg(
            num_sessions=("session_id", "count"),
            main_device=("device_type", lambda x: x.value_counts().idxmax()),
        )
        .reset_index()
    )
    log_agg = log_agg.merge(months_active, on="customer_id", how="left")
    log_agg["logins_per_month"] = (
        log_agg["num_sessions"] / log_agg["active_months"]
    ).round(2)
    log_agg = log_agg.drop(columns=["active_months"])
    logger.info("Aggregated T11 server log sessions per customer (%d rows)", len(log_agg))

    # ------------------------------------------------------------------ #
    # Build final per-customer base table and join everything             #
    # ------------------------------------------------------------------ #

    base = cust.rename(columns={"id": "customer_id"})

    # Join subscription (provides tenure, churn_label, plan type)
    base = base.merge(
        sub[[
            "subscription_id", "start_date", "end_date",
            "auto_renew", "subscription_type_name",
            "tenure_days", "churn_label",
        ]],
        on="subscription_id",
        how="left",
    )

    # Join all feature groups
    for agg_df, label in [
        (spend_agg,       "T10 spend"),
        (items_agg,       "T10 items"),
        (undelivered_agg, "T10 undelivered"),
        (review_agg,      "T10 reviews"),
        (crm_agg,         "T11 CRM"),
        (log_agg,         "T11 server log"),
        (survey_clean,    "T11 survey"),
    ]:
        base = base.merge(agg_df, on="customer_id", how="left")
        logger.info("Joined %s features onto base (%d rows)", label, len(base))

    # Fill numeric NaNs with 0 for customers with no records (T09 rule 14)
    for col in _FILLZERO_COLS:
        if col in base.columns:
            n_filled = base[col].isna().sum()
            if n_filled:
                base[col] = base[col].fillna(0)
                logger.info("Filled %d NaN → 0 in '%s'", n_filled, col)

    # Prediction-point features: only events before each customer's prediction date
    point_features = build_prediction_point_features(
        customers=base[["customer_id", "start_date", "end_date"]],
        sale=sale,
        pay=pay,
        sale_prod=sale_prod,
        prod_review=prod_review,
        crm=crm_clean,
        server_log=log_clean,
        lead_days=lead_days,
    )
    base = base.merge(point_features, on="customer_id", how="left")
    logger.info("Joined prediction-point features onto base (%d rows)", len(base))

    # Reorder columns: identifiers → subscription → T10 → T11 → survey → prediction point
    col_order = [
        "customer_id", "county", "subscription_id",
        "subscription_type_name", "start_date", "end_date",
        "auto_renew", "tenure_days", "churn_label",
        "num_purchases", "total_spend_gbp", "num_items_ordered",
        "num_undelivered_orders", "avg_star_rating", "num_reviews",
        "num_crm_interactions", "num_complaints",
        "num_email_contacts", "num_livechat_contacts", "num_telephone_contacts",
        "num_sessions", "logins_per_month", "main_device",
        "reported_income", "nps_recommend", "satisfaction_score",
        "online_comparison_freq",
    ] + PREDICTION_POINT_COLUMNS
    # Keep only columns that exist, then append any extras not in the list
    existing_ordered = [c for c in col_order if c in base.columns]
    extras = [c for c in base.columns if c not in col_order]
    base = base[existing_ordered + extras]

    logger.info(
        "--- build_customer_dataset complete: %d rows × %d cols ---",
        len(base),
        base.shape[1],
    )
    return base
