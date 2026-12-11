"""
Apache Airflow DAG for Scheduled 7-Day Credit Drift Monitoring (RSGE).
Pulls recent scoring payloads & calibrated PD scores from PostgreSQL `prediction_audit`
and compares them against `artifacts/train.csv` using PSI and KS-test.
"""

from datetime import timedelta
import logging
import os

try:
    from airflow import DAG
    from airflow.decorators import task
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

        @task()
        def run_drift_audit():
            detector = DriftDetector(
                train_csv_path=os.getenv("TRAIN_BASELINE_PATH", os.path.join("artifacts", "train.csv")),
                psi_threshold=float(os.getenv("DRIFT_PSI_THRESHOLD", "0.20")),
                ks_p_threshold=float(os.getenv("DRIFT_KS_P_THRESHOLD", "0.01")),
            )
            report = detector.run_7day_audit(days=7)
            if report.get("alert_triggered"):
                raise RuntimeError(
                    "DRIFT ALERT TRIGGERED: PSI >= 0.20 or KS p-value < 0.01 detected. "
                    "Queue retraining pipeline."
                )
            else:
                logging.info("Drift audit completed: distributions within stability bounds.")
            return report

        run_drift_audit()
