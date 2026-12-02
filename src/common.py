"""Shared helpers: Snowflake pull of ANALYTICS.STG_CRITEO and a local cache."""
import os
from pathlib import Path

import pandas as pd
import snowflake.connector
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
CACHE = ROOT / "data" / "cache" / "stg_criteo.parquet"  # gitignored (*.parquet)
FEATURES = [f"f{i}" for i in range(12)]

RESULTS.mkdir(exist_ok=True)
ASSETS.mkdir(exist_ok=True)


def pull_stg_criteo() -> pd.DataFrame:
    """Pull ANALYTICS.STG_CRITEO from Snowflake; always suspend the warehouse after."""
    load_dotenv(ROOT / ".env")
    conn = snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        role=os.environ["SNOWFLAKE_ROLE"],
        warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        database="UPLIFT_DB",
        schema="ANALYTICS",
    )
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM ANALYTICS.STG_CRITEO")
        df = cur.fetch_pandas_all()
    finally:
        try:
            conn.cursor().execute("ALTER WAREHOUSE COMPUTE_WH SUSPEND")
        except snowflake.connector.errors.ProgrammingError as e:
            # Already suspended (e.g. auto-suspend fired): fine, and must not mask a real error.
            print(f"warehouse suspend skipped: {e.msg}")
        finally:
            conn.close()
    df.columns = [c.lower() for c in df.columns]
    assert "exposure" not in df.columns, "exposure must not be in STG_CRITEO"
    df[FEATURES] = df[FEATURES].astype("float64")
    for c in ("treatment", "conversion", "visit"):
        df[c] = df[c].astype("int8")
    return df


def _canonical_order(df: pd.DataFrame) -> pd.DataFrame:
    """Snowflake returns rows in arbitrary order and the table has no id column, so sort on every
    column. Without this, row-order-dependent steps (train/test split) change between pulls."""
    return df.sort_values(FEATURES + ["treatment", "conversion", "visit"], kind="stable").reset_index(drop=True)


def load_stg_criteo(refresh: bool = False) -> pd.DataFrame:
    """Return STG_CRITEO in canonical row order, from the local cache when available."""
    if CACHE.exists() and not refresh:
        df = pd.read_parquet(CACHE)
    else:
        df = pull_stg_criteo()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(CACHE, index=False)
    assert "exposure" not in df.columns
    return _canonical_order(df)
