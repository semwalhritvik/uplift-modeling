"""Criteo uplift pipeline: Snowflake load -> dbt build -> A/B + Lin adjustment -> T-learner uplift."""
from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

REPO = Path(__file__).resolve().parent.parent  # repo root, so paths work from any cwd
PY = f"{REPO}/.venv/bin/python"  # Python 3.15 env: loader + stats/ML scripts
DBT = f"{REPO}/.venv-dbt/bin/dbt"  # Python 3.11 env: dbt-snowflake (+ Airflow)

with DAG(
    dag_id="criteo_uplift_pipeline",
    description="Load Criteo sample to Snowflake, build dbt models, run stats and uplift modeling",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["uplift", "criteo"],
) as dag:
    load_to_snowflake = BashOperator(
        task_id="load_to_snowflake",
        # Loads the existing criteo_3m.parquet (no re-download); the script is idempotent
        # (CREATE OR REPLACE TABLE + PUT OVERWRITE).
        bash_command=f"cd {REPO} && {PY} src/00_load_to_snowflake.py",
    )

    dbt_build = BashOperator(
        task_id="dbt_build",
        bash_command=(
            f"cd {REPO} && set -a && source .env && set +a && "
            f"export DBT_PROFILES_DIR={REPO}/uplift_dbt && "
            f"{DBT} build --project-dir {REPO}/uplift_dbt"
        ),
    )

    ab_and_covariate_adjustment = BashOperator(
        task_id="ab_and_covariate_adjustment",
        bash_command=f"cd {REPO} && {PY} src/01_ab_baseline.py && {PY} src/02_covariate_adjustment.py",
    )

    train_and_eval_uplift = BashOperator(
        task_id="train_and_eval_uplift",
        bash_command=f"cd {REPO} && {PY} src/03_uplift_model.py",
    )

    load_to_snowflake >> dbt_build >> ab_and_covariate_adjustment >> train_and_eval_uplift
