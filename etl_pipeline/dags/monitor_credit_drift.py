"""
Apache Airflow DAG for Scheduled 7-Day Credit Drift Monitoring (RSGE).
Pulls recent scoring payloads & calibrated PD scores from PostgreSQL `prediction_audit`,
compares them against `artifacts/train.csv` using PSI and KS-test, and triggers
`rsge_retraining_pipeline` automatically when drift breaches thresholds.
"""

from datetime import timedelta
import logging
import os

try:
    from airflow import DAG
    from airflow.decorators import task
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator
    from airflow.utils.timezone import datetime as tz_datetime
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False

from src.RSGE.monitoring.drift_detector import DriftDetector

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

if AIRFLOW_AVAILABLE:
    with DAG(
        dag_id="monitor_credit_drift",
        default_args=default_args,
        schedule="@daily",
        start_date=tz_datetime(2026, 1, 1),
        catchup=False,
        tags=["rsge", "drift", "monitoring", "psi", "ks"],
    ) as dag:

        @task.branch()
        def evaluate_drift_and_route():
            detector = DriftDetector(
                train_csv_path=os.getenv("TRAIN_BASELINE_PATH", os.path.join("artifacts", "train.csv")),
                psi_threshold=float(os.getenv("DRIFT_PSI_THRESHOLD", "0.20")),
                ks_p_threshold=float(os.getenv("DRIFT_KS_P_THRESHOLD", "0.01")),
            )
            report = detector.run_7day_audit(days=7)
            if report.get("alert_triggered"):
                logging.error(
                    "DRIFT ALERT TRIGGERED: PSI >= 0.20 or KS p-value < 0.01 detected. "
                    "Routing to automated retraining DAG."
                )
                return "trigger_retraining_dag"
            logging.info("Drift audit completed: distributions within stability bounds.")
            return "no_retraining_needed"

        trigger_retraining_dag = TriggerDagRunOperator(
            task_id="trigger_retraining_dag",
            trigger_dag_id="rsge_retraining_pipeline",
            wait_for_completion=False,
        )

        no_retraining_needed = EmptyOperator(task_id="no_retraining_needed")

        evaluate_drift_and_route() >> [trigger_retraining_dag, no_retraining_needed]
