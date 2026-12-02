#!/usr/bin/env python3
"""Load criteo_3m.parquet into UPLIFT_DB.RAW.CRITEO_SAMPLE via an internal stage."""
import os
from pathlib import Path

import snowflake.connector
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
PARQUET = ROOT / "criteo_3m.parquet"

load_dotenv(ROOT / ".env")

COLUMNS = ",\n    ".join(
    [f"f{i} FLOAT" for i in range(12)]
    + [f"{c} TINYINT" for c in ("treatment", "conversion", "visit", "exposure")]
)


def main() -> None:
    if not PARQUET.exists():
        raise FileNotFoundError(PARQUET)

    conn = snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        role=os.environ["SNOWFLAKE_ROLE"],
        warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        database=os.environ["SNOWFLAKE_DATABASE"],
        schema=os.environ["SNOWFLAKE_SCHEMA"],
    )
    try:
        cur = conn.cursor()

        def run(sql: str):
            print(f">> {' '.join(sql.split())[:110]}")
            cur.execute(sql)
            return cur.fetchall()

        run("ALTER WAREHOUSE COMPUTE_WH SET AUTO_SUSPEND = 60")
        run("CREATE STAGE IF NOT EXISTS RAW.CRITEO_STAGE FILE_FORMAT = (TYPE = PARQUET)")
        print(run(f"PUT file://{PARQUET} @RAW.CRITEO_STAGE OVERWRITE = TRUE"))
        # OR REPLACE keeps reruns idempotent (no duplicated rows).
        run(f"CREATE OR REPLACE TABLE RAW.CRITEO_SAMPLE (\n    {COLUMNS}\n)")
        print(run(
            "COPY INTO RAW.CRITEO_SAMPLE FROM @RAW.CRITEO_STAGE/criteo_3m.parquet "
            "FILE_FORMAT = (TYPE = PARQUET) MATCH_BY_COLUMN_NAME = CASE_INSENSITIVE "
            "PURGE = TRUE"
        ))
        n, nulls, t, c = run(
            "SELECT COUNT(*), SUM(CASE WHEN f0 IS NULL THEN 1 ELSE 0 END) AS null_check, "
            "AVG(treatment), AVG(conversion) FROM RAW.CRITEO_SAMPLE"
        )[0]
        print(f"rows={n:,} null_f0={nulls} treatment_rate={float(t):.4f} conversion_rate={float(c):.5f}")
        assert n == 3_000_000 and nulls == 0, "unexpected row count or nulls"
    finally:
        try:
            conn.cursor().execute("ALTER WAREHOUSE COMPUTE_WH SUSPEND")
        finally:
            conn.close()


if __name__ == "__main__":
    main()
