"""Tests for the load module — T12.

Tests:
- save_parquet writes a valid parquet file
- load_parquet reads back the dataframe matching the original shape and columns
- load_parquet raises FileNotFoundError when file does not exist
"""

from pathlib import Path

import pandas as pd
import pytest

from src.config import FINAL_DATASET_PATH
from src.etl import extract, transform, validate
from src.etl.load import load_parquet, save_parquet


class TestLoadModule:
    def test_save_and_load_parquet(self, tmp_path: Path):
        test_df = pd.DataFrame({
            "customer_id": [1, 2, 3],
            "total_spend_gbp": [10.5, 20.0, 30.25],
            "churn_label": [0, 1, 0],
        })
        file_path = tmp_path / "test_churn.parquet"

        save_parquet(test_df, path=file_path)
        assert file_path.exists()

        loaded_df = load_parquet(path=file_path)
        assert loaded_df.shape == test_df.shape
        assert list(loaded_df.columns) == list(test_df.columns)
        pd.testing.assert_frame_equal(test_df, loaded_df)

    def test_load_non_existent_file_raises(self, tmp_path: Path):
        file_path = tmp_path / "does_not_exist.parquet"
        with pytest.raises(FileNotFoundError, match="Parquet file not found"):
            load_parquet(path=file_path)

    def test_end_to_end_etl_pipeline(self, tmp_path: Path):
        """End-to-end test of the full ETL pipeline with schema and row validation (T12)."""
        db = extract.extract_db()
        crm = extract.extract_crm()
        server_log = extract.extract_server_log()
        survey = extract.extract_survey()

        churn_df = transform.build_customer_dataset(db, crm, server_log, survey)
        assert len(churn_df) == 221
        assert churn_df["customer_id"].nunique() == 221

        # Re-run quality checks before saving
        validate.run_all_checks(churn_df)

        tmp_parquet = tmp_path / "churn_dataset.parquet"
        save_parquet(churn_df, path=tmp_parquet)
        assert tmp_parquet.exists()

        # Read it back and assert schema and row count
        df_read = load_parquet(path=tmp_parquet)
        assert len(df_read) == 221
        assert df_read.shape == churn_df.shape
        assert set(df_read.columns) == set(churn_df.columns)

        # Re-run quality checks on loaded dataset
        validate.run_all_checks(df_read)
