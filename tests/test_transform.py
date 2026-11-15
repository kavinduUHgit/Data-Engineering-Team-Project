"""Tests for the transform module — T09 cleaning rules.

Every test uses a small inline DataFrame (no file I/O) so they run fast
and are self-contained.  One test class per cleaning function.

T09 rules tested
----------------
1.  clean_crm  — rename recieved_datatime → received_datetime
2.  clean_crm  — strip list notation from platform
3.  clean_crm  — cast received_datetime to datetime64 (mixed formats)
4.  clean_crm  — unparseable dates become NaT (not an error)
5.  clean_server_log — parse user_agent → device_type
6.  clean_server_log — resolve login email → customer_id
7.  clean_server_log — drop PII columns ip and login
8.  clean_server_log — cast datetime to datetime64
9.  clean_server_log — unmatched emails produce NaN customer_id
10. clean_survey — resolve email → customer_id
11. clean_survey — drop PII column email
12. clean_survey — unmatched emails produce NaN customer_id
13. clean_customer — drop PII columns (name, email, password_hash,
                     address_line_1, address_line_2, postcode)
14. clean_customer — county column is kept
15. clean_payment  — pence → pounds (÷ 100)
16. clean_payment  — original amount column dropped; amount_gbp present
17. clean_payment  — 299 pence → 2.99 pounds, 1199 → 11.99, 799 → 7.99
18. clean_product  — pence → pounds (÷ 100)
19. clean_product  — original price column dropped; price_gbp present
20. clean_sale     — date strings cast to datetime64
21. clean_sale     — NaN date strings become NaT (not an error)
22. clean_subscription — date strings cast to datetime64
23. _parse_device_type — Mobile, Tablet, Bot, Desktop, Other categories
24. _strip_platform_list — strips ['x'] notation; leaves plain strings alone
"""

import pandas as pd
import pytest

from src.etl.transform import (
    _parse_device_type,
    _strip_platform_list,
    clean_crm,
    clean_customer,
    clean_payment,
    clean_product,
    clean_sale,
    clean_server_log,
    clean_subscription,
    clean_survey,
)


# ---------------------------------------------------------------------------
# Helper — minimal customer DataFrame for email → id lookups
# ---------------------------------------------------------------------------

@pytest.fixture()
def customer_lookup() -> pd.DataFrame:
    """Three-row customer table with id and email columns."""
    return pd.DataFrame({
        "id": [1, 2, 3],
        "email": ["alice@example.com", "bob@example.com", "carol@example.com"],
    })


# ---------------------------------------------------------------------------
# _strip_platform_list
# ---------------------------------------------------------------------------

class TestStripPlatformList:
    """Tests for the _strip_platform_list helper (T09 rule 2)."""

    def test_strips_email_list(self):
        assert _strip_platform_list("['e-mail']") == "e-mail"

    def test_strips_live_chat_list(self):
        assert _strip_platform_list("['live-chat']") == "live-chat"

    def test_strips_telephone_list(self):
        assert _strip_platform_list("['telephone']") == "telephone"

    def test_leaves_plain_string_unchanged(self):
        assert _strip_platform_list("telephone") == "telephone"

    def test_strips_whitespace(self):
        assert _strip_platform_list("  ['e-mail']  ") == "e-mail"


# ---------------------------------------------------------------------------
# _parse_device_type
# ---------------------------------------------------------------------------

class TestParseDeviceType:
    """Tests for the _parse_device_type helper (T09 rule 4)."""

    def test_mobile_android(self):
        assert _parse_device_type("Mozilla/5.0 (Mobile; Android 11)") == "Mobile"

    def test_mobile_iphone(self):
        assert _parse_device_type("Mozilla/5.0 (iPhone; CPU iPhone OS 15)") == "Mobile"

    def test_desktop_laptop(self):
        assert _parse_device_type("Mozilla/5.0 (Desktop/Laptop; Windows NT 10.0)") == "Desktop"

    def test_desktop_mozilla(self):
        assert _parse_device_type("Mozilla/5.0 (Windows NT 10.0; Win64; x64)") == "Desktop"

    def test_tablet_ipad(self):
        assert _parse_device_type("Mozilla/5.0 (iPad; CPU OS 14)") == "Tablet"

    def test_bot_googlebot(self):
        assert _parse_device_type("Googlebot/2.1 (+http://www.google.com/bot.html)") == "Bot"

    def test_bot_crawler(self):
        assert _parse_device_type("SomeCrawler/1.0") == "Bot"

    def test_empty_string_is_other(self):
        assert _parse_device_type("") == "Other"

    def test_none_is_other(self):
        assert _parse_device_type(None) == "Other"

    def test_nan_is_other(self):
        assert _parse_device_type(float("nan")) == "Other"


# ---------------------------------------------------------------------------
# clean_crm
# ---------------------------------------------------------------------------

class TestCleanCrm:
    """Tests for clean_crm() covering T09 rules 1–4."""

    @pytest.fixture()
    def raw_crm(self) -> pd.DataFrame:
        return pd.DataFrame({
            "customer_id": [1, 2, 3],
            "recieved_datatime": [
                "2026-01-01 00:42:47.000",
                "2026-01-02 10:15:00.000",
                "not-a-date",           # bad date — should become NaT
            ],
            "platform": ["['e-mail']", "['live-chat']", "['telephone']"],
            "type": ["complaint", "query", "query"],
        })

    def test_column_renamed(self, raw_crm):
        """T09 rule 1: recieved_datatime → received_datetime."""
        result = clean_crm(raw_crm)
        assert "received_datetime" in result.columns
        assert "recieved_datatime" not in result.columns

    def test_datetime_is_datetime64(self, raw_crm):
        """T09 rule 3: received_datetime cast to datetime64."""
        result = clean_crm(raw_crm)
        assert pd.api.types.is_datetime64_any_dtype(result["received_datetime"])

    def test_valid_dates_parsed_correctly(self, raw_crm):
        """T09 rule 3: valid date strings are parsed without error."""
        result = clean_crm(raw_crm)
        assert result["received_datetime"].iloc[0] == pd.Timestamp("2026-01-01 00:42:47")
        assert result["received_datetime"].iloc[1] == pd.Timestamp("2026-01-02 10:15:00")

    def test_bad_date_becomes_nat(self, raw_crm):
        """T09 rule 4: unparseable date strings become NaT, not an exception."""
        result = clean_crm(raw_crm)
        assert pd.isna(result["received_datetime"].iloc[2])

    def test_platform_list_stripped(self, raw_crm):
        """T09 rule 2: ['e-mail'] → e-mail, etc."""
        result = clean_crm(raw_crm)
        assert list(result["platform"]) == ["e-mail", "live-chat", "telephone"]

    def test_other_columns_unchanged(self, raw_crm):
        """customer_id and type columns are preserved."""
        result = clean_crm(raw_crm)
        assert list(result["customer_id"]) == [1, 2, 3]
        assert list(result["type"]) == ["complaint", "query", "query"]

    def test_input_not_mutated(self, raw_crm):
        """The original DataFrame must not be modified."""
        original_col = raw_crm.columns.tolist()
        clean_crm(raw_crm)
        assert raw_crm.columns.tolist() == original_col


# ---------------------------------------------------------------------------
# clean_server_log
# ---------------------------------------------------------------------------

class TestCleanServerLog:
    """Tests for clean_server_log() covering T09 rules 5–9."""

    @pytest.fixture()
    def raw_log(self) -> pd.DataFrame:
        return pd.DataFrame({
            "datetime": ["2026-01-01 02:08:21.000", "2026-01-01 03:00:00.000"],
            "session_id": ["sess_abc", "sess_def"],
            "ip": ["239.66.231.182", "200.200.140.49"],
            "login": ["alice@example.com", "unknown@nowhere.com"],
            "user_agent": [
                "Mozilla/5.0 (Mobile; Android 11)",
                "Mozilla/5.0 (Desktop/Laptop; Windows NT 10.0)",
            ],
        })

    def test_ip_dropped(self, raw_log, customer_lookup):
        """T09 rule 6: ip column dropped (PII)."""
        result = clean_server_log(raw_log, customer_lookup)
        assert "ip" not in result.columns

    def test_login_dropped(self, raw_log, customer_lookup):
        """T09 rule 5: login (email) column dropped (PII)."""
        result = clean_server_log(raw_log, customer_lookup)
        assert "login" not in result.columns

    def test_user_agent_dropped(self, raw_log, customer_lookup):
        """T09 rule 4: raw user_agent string removed."""
        result = clean_server_log(raw_log, customer_lookup)
        assert "user_agent" not in result.columns

    def test_device_type_added(self, raw_log, customer_lookup):
        """T09 rule 4: device_type column is present."""
        result = clean_server_log(raw_log, customer_lookup)
        assert "device_type" in result.columns

    def test_device_type_values(self, raw_log, customer_lookup):
        """T09 rule 4: Mobile and Desktop correctly parsed."""
        result = clean_server_log(raw_log, customer_lookup)
        assert result["device_type"].iloc[0] == "Mobile"
        assert result["device_type"].iloc[1] == "Desktop"

    def test_matched_email_resolves_to_customer_id(self, raw_log, customer_lookup):
        """T09 rule 5: alice@example.com → customer_id 1."""
        result = clean_server_log(raw_log, customer_lookup)
        assert result["customer_id"].iloc[0] == 1

    def test_unmatched_email_gives_nan(self, raw_log, customer_lookup):
        """T09 rule 9: unknown email → NaN customer_id."""
        result = clean_server_log(raw_log, customer_lookup)
        assert pd.isna(result["customer_id"].iloc[1])

    def test_datetime_is_datetime64(self, raw_log, customer_lookup):
        """T09 rule 7: datetime cast to datetime64."""
        result = clean_server_log(raw_log, customer_lookup)
        assert pd.api.types.is_datetime64_any_dtype(result["datetime"])

    def test_input_not_mutated(self, raw_log, customer_lookup):
        """The original DataFrame must not be modified."""
        original_cols = raw_log.columns.tolist()
        clean_server_log(raw_log, customer_lookup)
        assert raw_log.columns.tolist() == original_cols


# ---------------------------------------------------------------------------
# clean_survey
# ---------------------------------------------------------------------------

class TestCleanSurvey:
    """Tests for clean_survey() covering T09 rules 10–12."""

    @pytest.fixture()
    def raw_survey(self) -> pd.DataFrame:
        return pd.DataFrame({
            "email": ["alice@example.com", "bob@example.com", "ghost@nowhere.com"],
            "reported_income": ["26k-30k", "34k-38k", "50k+"],
            "nps_recommend": [8, 5, 9],
            "satisfaction_score": [6, 8, 7],
            "online_comparison_freq": [5, 9, 3],
        })

    def test_email_dropped(self, raw_survey, customer_lookup):
        """T09 rule 10/11: email column removed (PII)."""
        result = clean_survey(raw_survey, customer_lookup)
        assert "email" not in result.columns

    def test_customer_id_added(self, raw_survey, customer_lookup):
        """T09 rule 10: customer_id column present."""
        result = clean_survey(raw_survey, customer_lookup)
        assert "customer_id" in result.columns

    def test_matched_email_resolved(self, raw_survey, customer_lookup):
        """T09 rule 10: alice → 1, bob → 2."""
        result = clean_survey(raw_survey, customer_lookup)
        assert result["customer_id"].iloc[0] == 1
        assert result["customer_id"].iloc[1] == 2

    def test_unmatched_email_gives_nan(self, raw_survey, customer_lookup):
        """T09 rule 12: ghost email → NaN customer_id."""
        result = clean_survey(raw_survey, customer_lookup)
        assert pd.isna(result["customer_id"].iloc[2])

    def test_other_columns_preserved(self, raw_survey, customer_lookup):
        """survey answer columns are unchanged."""
        result = clean_survey(raw_survey, customer_lookup)
        assert "nps_recommend" in result.columns
        assert "satisfaction_score" in result.columns
        assert "reported_income" in result.columns

    def test_input_not_mutated(self, raw_survey, customer_lookup):
        """The original DataFrame must not be modified."""
        original_cols = raw_survey.columns.tolist()
        clean_survey(raw_survey, customer_lookup)
        assert raw_survey.columns.tolist() == original_cols


# ---------------------------------------------------------------------------
# clean_customer
# ---------------------------------------------------------------------------

class TestCleanCustomer:
    """Tests for clean_customer() covering T09 rules 13–14."""

    @pytest.fixture()
    def raw_customer(self) -> pd.DataFrame:
        return pd.DataFrame({
            "id": [1, 2],
            "name": ["Alice Smith", "Bob Jones"],
            "email": ["alice@example.com", "bob@example.com"],
            "password_hash": ["abc123", "def456"],
            "address_line_1": ["1 High St", "2 Low Rd"],
            "address_line_2": ["", "Flat 3"],
            "county": ["Berkshire", "Oxfordshire"],
            "postcode": ["SL6 1CD", "OX7 5GH"],
            "subscription_id": [1, 2],
        })

    def test_name_dropped(self, raw_customer):
        """T09 rule 13: name dropped (PII)."""
        result = clean_customer(raw_customer)
        assert "name" not in result.columns

    def test_email_dropped(self, raw_customer):
        """T09 rule 13: email dropped (PII)."""
        result = clean_customer(raw_customer)
        assert "email" not in result.columns

    def test_password_hash_dropped(self, raw_customer):
        """T09 rule 13: password_hash dropped (sensitive)."""
        result = clean_customer(raw_customer)
        assert "password_hash" not in result.columns

    def test_address_line_1_dropped(self, raw_customer):
        """T09 rule 13: address_line_1 dropped (PII)."""
        result = clean_customer(raw_customer)
        assert "address_line_1" not in result.columns

    def test_address_line_2_dropped(self, raw_customer):
        """T09 rule 13: address_line_2 dropped (PII)."""
        result = clean_customer(raw_customer)
        assert "address_line_2" not in result.columns

    def test_postcode_dropped(self, raw_customer):
        """T09 rule 13: postcode dropped (PII)."""
        result = clean_customer(raw_customer)
        assert "postcode" not in result.columns

    def test_county_kept(self, raw_customer):
        """T09 rule 14: county retained (broad geography, low risk)."""
        result = clean_customer(raw_customer)
        assert "county" in result.columns
        assert list(result["county"]) == ["Berkshire", "Oxfordshire"]

    def test_id_and_subscription_id_kept(self, raw_customer):
        """Non-PII columns id and subscription_id are preserved."""
        result = clean_customer(raw_customer)
        assert "id" in result.columns
        assert "subscription_id" in result.columns

    def test_input_not_mutated(self, raw_customer):
        """The original DataFrame must not be modified."""
        original_cols = raw_customer.columns.tolist()
        clean_customer(raw_customer)
        assert raw_customer.columns.tolist() == original_cols


# ---------------------------------------------------------------------------
# clean_payment
# ---------------------------------------------------------------------------

class TestCleanPayment:
    """Tests for clean_payment() covering T09 rules 15–17."""

    @pytest.fixture()
    def raw_payment(self) -> pd.DataFrame:
        return pd.DataFrame({
            "id": [1, 2, 3],
            "amount": [299, 1199, 799],
            "payment_gateway": ["paypool", "cardpay", "directdebit"],
            "transaction_reference": ["ref1", "ref2", "ref3"],
        })

    def test_amount_gbp_added(self, raw_payment):
        """T09 rule 16: amount_gbp column is present."""
        result = clean_payment(raw_payment)
        assert "amount_gbp" in result.columns

    def test_amount_pence_dropped(self, raw_payment):
        """T09 rule 16: original amount (pence) column is removed."""
        result = clean_payment(raw_payment)
        assert "amount" not in result.columns

    def test_299_pence_is_2_99_pounds(self, raw_payment):
        """T09 rule 17: 299 pence → £2.99."""
        result = clean_payment(raw_payment)
        assert result["amount_gbp"].iloc[0] == pytest.approx(2.99)

    def test_1199_pence_is_11_99_pounds(self, raw_payment):
        """T09 rule 17: 1199 pence → £11.99."""
        result = clean_payment(raw_payment)
        assert result["amount_gbp"].iloc[1] == pytest.approx(11.99)

    def test_799_pence_is_7_99_pounds(self, raw_payment):
        """T09 rule 17: 799 pence → £7.99."""
        result = clean_payment(raw_payment)
        assert result["amount_gbp"].iloc[2] == pytest.approx(7.99)

    def test_amount_gbp_is_float(self, raw_payment):
        """amount_gbp should be float dtype."""
        result = clean_payment(raw_payment)
        assert pd.api.types.is_float_dtype(result["amount_gbp"])

    def test_input_not_mutated(self, raw_payment):
        original_cols = raw_payment.columns.tolist()
        clean_payment(raw_payment)
        assert raw_payment.columns.tolist() == original_cols


# ---------------------------------------------------------------------------
# clean_product
# ---------------------------------------------------------------------------

class TestCleanProduct:
    """Tests for clean_product() covering T09 rules 18–19."""

    @pytest.fixture()
    def raw_product(self) -> pd.DataFrame:
        return pd.DataFrame({
            "id": [1, 2, 3],
            "name": ["Premium sub", "Basic sub", "SuperSaver sub"],
            "price": [1199, 799, 299],
            "product_category_id": [None, None, None],
        })

    def test_price_gbp_added(self, raw_product):
        """T09 rule 18: price_gbp column present."""
        result = clean_product(raw_product)
        assert "price_gbp" in result.columns

    def test_price_pence_dropped(self, raw_product):
        """T09 rule 19: original price (pence) removed."""
        result = clean_product(raw_product)
        assert "price" not in result.columns

    def test_1199_pence_is_11_99_pounds(self, raw_product):
        result = clean_product(raw_product)
        assert result["price_gbp"].iloc[0] == pytest.approx(11.99)

    def test_799_pence_is_7_99_pounds(self, raw_product):
        result = clean_product(raw_product)
        assert result["price_gbp"].iloc[1] == pytest.approx(7.99)

    def test_299_pence_is_2_99_pounds(self, raw_product):
        result = clean_product(raw_product)
        assert result["price_gbp"].iloc[2] == pytest.approx(2.99)

    def test_input_not_mutated(self, raw_product):
        original_cols = raw_product.columns.tolist()
        clean_product(raw_product)
        assert raw_product.columns.tolist() == original_cols


# ---------------------------------------------------------------------------
# clean_sale
# ---------------------------------------------------------------------------

class TestCleanSale:
    """Tests for clean_sale() covering T09 rules 20–21."""

    @pytest.fixture()
    def raw_sale(self) -> pd.DataFrame:
        return pd.DataFrame({
            "id": [1, 2, 3],
            "order_date": [
                "2026-01-01 00:00:00.000",
                "2026-02-14 12:30:00.000",
                "2026-03-10 09:00:00.000",
            ],
            "expected_date": ["2026-01-05 00:00:00.000", None, "2026-03-14 00:00:00.000"],
            "delivered_date": [None, None, "2026-03-13 00:00:00.000"],
            "customer_id": [1, 2, 3],
            "payment_id": [1, 2, 3],
        })

    def test_order_date_is_datetime64(self, raw_sale):
        """T09 rule 20: order_date cast to datetime64."""
        result = clean_sale(raw_sale)
        assert pd.api.types.is_datetime64_any_dtype(result["order_date"])

    def test_expected_date_is_datetime64(self, raw_sale):
        """T09 rule 20: expected_date cast to datetime64."""
        result = clean_sale(raw_sale)
        assert pd.api.types.is_datetime64_any_dtype(result["expected_date"])

    def test_delivered_date_is_datetime64(self, raw_sale):
        """T09 rule 20: delivered_date cast to datetime64."""
        result = clean_sale(raw_sale)
        assert pd.api.types.is_datetime64_any_dtype(result["delivered_date"])

    def test_null_expected_date_is_nat(self, raw_sale):
        """T09 rule 21: None / NaN expected_date becomes NaT."""
        result = clean_sale(raw_sale)
        assert pd.isna(result["expected_date"].iloc[1])

    def test_null_delivered_date_is_nat(self, raw_sale):
        """T09 rule 21: None / NaN delivered_date becomes NaT."""
        result = clean_sale(raw_sale)
        assert pd.isna(result["delivered_date"].iloc[0])
        assert pd.isna(result["delivered_date"].iloc[1])

    def test_valid_order_date_parsed(self, raw_sale):
        result = clean_sale(raw_sale)
        assert result["order_date"].iloc[0] == pd.Timestamp("2026-01-01 00:00:00")

    def test_input_not_mutated(self, raw_sale):
        original_cols = raw_sale.columns.tolist()
        clean_sale(raw_sale)
        assert raw_sale.columns.tolist() == original_cols


# ---------------------------------------------------------------------------
# clean_subscription
# ---------------------------------------------------------------------------

class TestCleanSubscription:
    """Tests for clean_subscription() covering T09 rule 22."""

    @pytest.fixture()
    def raw_sub(self) -> pd.DataFrame:
        return pd.DataFrame({
            "id": [1, 2],
            "start_date": ["2026-01-01 00:00:00.000", "2026-02-01 00:00:00.000"],
            "end_date": ["2026-01-31 00:00:00.000", None],
            "auto_renew": [0, 1],
            "subscription_type_id": [3, 1],
        })

    def test_start_date_is_datetime64(self, raw_sub):
        """T09 rule 22: start_date cast to datetime64."""
        result = clean_subscription(raw_sub)
        assert pd.api.types.is_datetime64_any_dtype(result["start_date"])

    def test_end_date_is_datetime64(self, raw_sub):
        """T09 rule 22: end_date cast to datetime64."""
        result = clean_subscription(raw_sub)
        assert pd.api.types.is_datetime64_any_dtype(result["end_date"])

    def test_null_end_date_is_nat(self, raw_sub):
        """Null end_date becomes NaT."""
        result = clean_subscription(raw_sub)
        assert pd.isna(result["end_date"].iloc[1])

    def test_valid_start_date_parsed(self, raw_sub):
        result = clean_subscription(raw_sub)
        assert result["start_date"].iloc[0] == pd.Timestamp("2026-01-01 00:00:00")

    def test_input_not_mutated(self, raw_sub):
        original_cols = raw_sub.columns.tolist()
        clean_subscription(raw_sub)
        assert raw_sub.columns.tolist() == original_cols

