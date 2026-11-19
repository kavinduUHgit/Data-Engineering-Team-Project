"""Save and load the final cleaned dataset as a Parquet file.

Parquet is used instead of CSV because it's faster to read back and
preserves column types (dates, ints etc.) without any extra casting.
"""

from pathlib import Path

import pandas as pd

from src.config import CLEANED_DIR, FINAL_DATASET_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_parquet(df: pd.DataFrame, path=FINAL_DATASET_PATH) -> None:
    """Write the per-customer DataFrame to Parquet.

    Creates the output directory if it doesn't exist yet.
    Default path is output/cleaned/churn_dataset.parquet.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Saved %d rows x %d cols -> %s", len(df), df.shape[1], path)


def load_parquet(path=FINAL_DATASET_PATH) -> pd.DataFrame:
    """Read the Parquet file back and return as a DataFrame.

    Raises FileNotFoundError if the file hasn't been created yet.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    df = pd.read_parquet(path, engine="pyarrow")
    logger.info("Loaded %d rows x %d cols from %s", len(df), df.shape[1], path)
    return df
