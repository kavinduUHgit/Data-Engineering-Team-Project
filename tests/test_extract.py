"""Tests for the extract module — T06.

These tests verify that:
- extract_db() returns the expected tables with the right columns.
- extract_crm() returns the right columns.
- extract_server_log() returns the right columns.
- extract_survey() returns the right columns.

All tests read from the actual raw data files (they are small enough to be
fast) so we don't need mock data.
"""

import pandas as pd
import pytest

from src.etl.extract import extract_crm, extract_db, extract_server_log, extract_survey


class TestExtractDb:
    """Tests for extract_db()."""

    @pytest.fixture(scope="class")
    def db(self):
        return extract_db()

    def test_returns_dict(self, db):
        assert isinstance(db, dict)

    def test_expected_tables_present(self, db):
        expected = {
            "customer", "payment", "product", "product_category",
            "product_review", "sale", "sale_product", "subscription",
            "subscription_type",
        }
        assert expected.issubset(set(db.keys()))

    def test_customer_has_221_rows(self, db):
        assert len(db["customer"]) == 221

    def test_customer_columns(self, db):
        required_cols = {"id", "name", "email", "subscription_id"}
        assert required_cols.issubset(set(db["customer"].columns))

    def test_payment_amount_is_integer(self, db):
        # Raw pence values should be integers
        assert pd.api.types.is_integer_dtype(db["payment"]["amount"])

    def test_sale_has_customer_id(self, db):
        assert "customer_id" in db["sale"].columns

    def test_subscription_221_rows(self, db):
        assert len(db["subscription"]) == 221


class TestExtractCrm:
    """Tests for extract_crm()."""

    @pytest.fixture(scope="class")
    def crm(self):
        return extract_crm()

    def test_is_dataframe(self, crm):
        assert isinstance(crm, pd.DataFrame)

    def test_expected_columns(self, crm):
        assert set(crm.columns) == {"customer_id", "recieved_datatime", "platform", "type"}

    def test_has_rows(self, crm):
        assert len(crm) > 0

    def test_customer_id_is_integer(self, crm):
        assert pd.api.types.is_integer_dtype(crm["customer_id"])


class TestExtractServerLog:
    """Tests for extract_server_log()."""

    @pytest.fixture(scope="class")
    def log(self):
        return extract_server_log()

    def test_is_dataframe(self, log):
        assert isinstance(log, pd.DataFrame)

    def test_expected_columns(self, log):
        assert set(log.columns) == {"datetime", "session_id", "ip", "login", "user_agent"}

    def test_has_rows(self, log):
        assert len(log) > 0


class TestExtractSurvey:
    """Tests for extract_survey()."""

    @pytest.fixture(scope="class")
    def survey(self):
        return extract_survey()

    def test_is_dataframe(self, survey):
        assert isinstance(survey, pd.DataFrame)

    def test_expected_columns(self, survey):
        expected = {"email", "reported_income", "nps_recommend", "satisfaction_score", "online_comparison_freq"}
        assert expected.issubset(set(survey.columns))

    def test_221_rows(self, survey):
        assert len(survey) == 221
