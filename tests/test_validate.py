"""Tests for data quality checks and validation module — T12 / T08.

Tests each validation check independently:
- check_no_duplicate_customer_ids
- check_minimum_row_count
- check_no_nulls_in_required_columns
- check_no_pii_columns
- check_schema
- check_dtypes
- check_value_ranges
- check_key_matches
- check_churn_label
- check_prediction_point_features
- run_all_checks
"""

import pandas as pd
import pytest

from src.etl.validate import (
    check_churn_label,
    check_dtypes,
    check_key_matches,
    check_minimum_row_count,
    check_no_duplicate_customer_ids,
    check_no_nulls_in_required_columns,
    check_no_pii_columns,
    check_prediction_point_features,
    check_schema,
    check_value_ranges,
    run_all_checks,
)


@pytest.fixture()
def valid_dataset() -> pd.DataFrame:
    """Fixture providing a valid minimal customer dataset satisfying all checks."""
    n_rows = 205
    return pd.DataFrame({
        "customer_id": range(1, n_rows + 1),
        "county": ["Berkshire"] * n_rows,
        "subscription_id": range(1, n_rows + 1),
        "subscription_type_name": ["Premium"] * n_rows,
        "start_date": pd.date_range("2026-01-01", periods=n_rows, freq="D"),
        "end_date": pd.date_range("2026-06-01", periods=n_rows, freq="D"),
        "auto_renew": [1] * (n_rows - 10) + [0] * 10,
        "tenure_days": [151] * n_rows,
        "churn_label": [0] * (n_rows - 10) + [1] * 10,
        "num_purchases": [5] * n_rows,
        "total_spend_gbp": [120.50] * n_rows,
        "num_items_ordered": [10] * n_rows,
        "num_undelivered_orders": [0.0] * n_rows,
        "avg_star_rating": [4.2] * n_rows,
        "num_reviews": [3.0] * n_rows,
        "num_crm_interactions": [2.0] * n_rows,
        "num_complaints": [0.0] * n_rows,
        "num_email_contacts": [1.0] * n_rows,
        "num_livechat_contacts": [1.0] * n_rows,
        "num_telephone_contacts": [0.0] * n_rows,
        "num_sessions": [40] * n_rows,
        "logins_per_month": [8.0] * n_rows,
        "main_device": ["Desktop"] * n_rows,
        "reported_income": ["26k-30k"] * n_rows,
        "nps_recommend": [9] * n_rows,
        "satisfaction_score": [8] * n_rows,
        "online_comparison_freq": [4] * n_rows,
        # Prediction-point features: 7 days before end_date, counts below the totals above
        "prediction_date": pd.date_range("2026-05-25", periods=n_rows, freq="D"),
        "obs_days": [144.0] * n_rows,
        "obs_num_orders": [4] * n_rows,
        "obs_num_items": [8] * n_rows,
        "obs_spend_gbp": [100.25] * n_rows,
        "obs_num_reviews": [2] * n_rows,
        "obs_avg_star_rating": [4.0] * n_rows,
        "obs_num_crm_contacts": [1] * n_rows,
        "obs_num_complaints": [0] * n_rows,
        "obs_num_logins": [30] * n_rows,
        "obs_num_login_days": [20] * n_rows,
        "days_since_last_login": [1.5] * n_rows,
        "days_since_last_order": [3.0] * n_rows,
        "days_since_last_contact": [10.0] * n_rows,
    })


class TestValidationChecks:
    def test_run_all_checks_passes_on_valid(self, valid_dataset):
        run_all_checks(valid_dataset)

    def test_duplicate_customer_ids_raises(self, valid_dataset):
        df = valid_dataset.copy()
        df.loc[1, "customer_id"] = df.loc[0, "customer_id"]
        with pytest.raises(ValueError, match="Duplicate customer_id"):
            check_no_duplicate_customer_ids(df)

    def test_minimum_row_count_raises(self, valid_dataset):
        df = valid_dataset.iloc[:50].copy()
        with pytest.raises(ValueError, match="expected at least"):
            check_minimum_row_count(df, min_rows=200)

    def test_nulls_in_required_columns_raises(self, valid_dataset):
        df = valid_dataset.copy()
        df.loc[0, "customer_id"] = None
        with pytest.raises(ValueError, match="Required column 'customer_id' has"):
            check_no_nulls_in_required_columns(df)

    def test_pii_columns_detected(self, valid_dataset):
        df = valid_dataset.copy()
        df["email"] = "test@example.com"
        with pytest.raises(ValueError, match="PII columns still present"):
            check_no_pii_columns(df)

    def test_missing_schema_column_raises(self, valid_dataset):
        df = valid_dataset.drop(columns=["churn_label"])
        with pytest.raises(ValueError, match="Missing expected columns"):
            check_schema(df)

    def test_invalid_dtype_kind_raises(self, valid_dataset):
        df = valid_dataset.copy()
        df["customer_id"] = df["customer_id"].astype(str)
        with pytest.raises(ValueError, match="has dtype kind 'O'"):
            check_dtypes(df)

    def test_value_out_of_range_raises(self, valid_dataset):
        df = valid_dataset.copy()
        df.loc[0, "nps_recommend"] = 99
        with pytest.raises(ValueError, match="out of range"):
            check_value_ranges(df)

    def test_key_matches_missing_subscription(self, valid_dataset):
        df = valid_dataset.copy()
        df.loc[0, "subscription_id"] = None
        with pytest.raises(ValueError, match="no matching subscription"):
            check_key_matches(df)

    def test_non_binary_churn_label_raises(self, valid_dataset):
        df = valid_dataset.copy()
        df.loc[0, "churn_label"] = 5
        with pytest.raises(ValueError, match="churn_label contains non-binary"):
            check_churn_label(df)

    def test_prediction_date_after_end_date_raises(self, valid_dataset):
        """The prediction date must never be later than the subscription end."""
        df = valid_dataset.copy()
        df.loc[0, "prediction_date"] = df.loc[0, "end_date"] + pd.Timedelta(days=1)
        with pytest.raises(ValueError, match="prediction_date is after end_date"):
            check_prediction_point_features(df)

    def test_obs_count_above_total_raises(self, valid_dataset):
        """A count before the prediction date cannot exceed the whole-period count."""
        df = valid_dataset.copy()
        df.loc[0, "obs_num_logins"] = df.loc[0, "num_sessions"] + 1
        with pytest.raises(ValueError, match="'obs_num_logins' exceeds 'num_sessions'"):
            check_prediction_point_features(df)

    def test_missing_prediction_point_column_raises(self, valid_dataset):
        """The schema check now requires the prediction-point columns."""
        df = valid_dataset.drop(columns=["days_since_last_login"])
        with pytest.raises(ValueError, match="Missing expected columns"):
            check_schema(df)
