#!/usr/bin/env python3
"""Draw a reproducible 3M-row sample of the Criteo Uplift dataset and save it as Parquet."""
from pathlib import Path

import duckdb

RAW_CSV = Path("data/raw/criteo-uplift-v2.1.csv")
OUT_PARQUET = Path("criteo_3m.parquet")
N_ROWS = 3_000_000
SEED = 42

FLOAT_COLS = [f"f{i}" for i in range(12)]
TINYINT_COLS = ["treatment", "conversion", "visit", "exposure"]


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(RAW_CSV)

    select_list = ",\n        ".join(
        [f"CAST({c} AS FLOAT) AS {c}" for c in FLOAT_COLS]
        + [f"CAST({c} AS TINYINT) AS {c}" for c in TINYINT_COLS]
    )

    con = duckdb.connect()
    # A single thread makes the row order, and so random() draws, deterministic.
    con.execute("SET threads = 1")
    con.execute("SET preserve_insertion_order = true")
    con.execute(f"SELECT setseed({SEED / 100})")  # setseed takes a value in [0, 1]

    OUT_PARQUET.unlink(missing_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
        {select_list}
            FROM (
                SELECT * FROM read_csv('{RAW_CSV}', header = true, auto_detect = true)
                ORDER BY random()
                LIMIT {N_ROWS}
            )
        ) TO '{OUT_PARQUET}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    n = con.execute(f"SELECT count(*) FROM '{OUT_PARQUET}'").fetchone()[0]
    print(f"Wrote {n:,} rows to {OUT_PARQUET}")
    print(con.execute(f"DESCRIBE SELECT * FROM '{OUT_PARQUET}'").fetchall())


if __name__ == "__main__":
    main()
