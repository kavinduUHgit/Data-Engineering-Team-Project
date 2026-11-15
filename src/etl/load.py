"""Load step — write the final cleaned dataset to Parquet and read it back.

The Parquet format is column-oriented and compressed, so it is much smaller
than a CSV and faster to load in later analysis notebooks.

Typical usage
-------------
    from src.etl.load import save_parquet, load_parquet
    save_parquet(df)
    df_check = load_parquet()
"""

from pathlib import Path

import pandas as pd

from src.config import CLEANED_DIR, FINAL_DATASET_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_parquet(
    df: pd.DataFrame,
    path=FINAL_DATASET_PATH,
) -> None:
    """Write the per-customer DataFrame to a Parquet file.

    Parameters
    ----------
    df : pd.DataFrame
        Final per-customer dataset (output of transform.build_customer_dataset).
    path : Path or str
        Destination file path.  Defaults to ``output/cleaned/churn_dataset.parquet``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Saved %d rows × %d cols to %s", len(df), df.shape[1], path)


def load_parquet(path=FINAL_DATASET_PATH) -> pd.DataFrame:
    """Read the saved Parquet file back into a DataFrame.

    Parameters
    ----------
    path : Path or str
        Source file path.  Defaults to ``output/cleaned/churn_dataset.parquet``.

    Returns
    -------
    pd.DataFrame
        The cleaned per-customer dataset.

    Raises
    ------
    FileNotFoundError
        If the Parquet file does not exist yet.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    df = pd.read_parquet(path, engine="pyarrow")
    logger.info("Loaded %d rows × %d cols from %s", len(df), df.shape[1], path)
    return df
