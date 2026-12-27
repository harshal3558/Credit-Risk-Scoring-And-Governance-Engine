"""
Apache Airflow DAG for Automated Retraining & Champion/Challenger Approval (RSGE).
Triggered automatically by `monitor_credit_drift` on PSI/KS breach or manually.
"""

from datetime import timedelta
import json
import logging
import os

try:
    from airflow import DAG
    from airflow.decorators import task
    from airflow.utils.timezone import datetime as tz_datetime
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

if AIRFLOW_AVAILABLE:
    with DAG(
        dag_id="rsge_retraining_pipeline",
        default_args=default_args,
        schedule=None,
        start_date=tz_datetime(2026, 1, 1),
        catchup=False,
        tags=["rsge", "retraining", "governance", "approval"],
    ) as dag:

        @task()
        def retrain_and_approve():
            from src.RSGE.components.data_ingestion import DataIngestion
            from src.RSGE.components.data_transformation import DataTransformation
            from src.RSGE.components.model_trainer import ModelTrainer
            from src.RSGE.utils import load_object

            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion()

            transformer = DataTransformation()
            train_arr, test_arr, pre_path = transformer.initiate_data_transformation(train_path, test_path)
            preprocessor = load_object(pre_path)
            val_arr = transformer.transform_csv(ingestion.ingestion_config.val_data_path, preprocessor)

            trainer = ModelTrainer()
            roc_auc = trainer.initiate_model_trainer(train_arr, test_arr, val_array=val_arr)

            approval_path = os.path.join("artifacts", "model_approval.json")
            if os.path.exists(approval_path):
                with open(approval_path, "r", encoding="utf-8") as f:
                    approval = json.load(f)
                logging.info(f"Approval decision: {approval['status']} (ROC-AUC={roc_auc:.4f})")
                return approval
            return {"status": "APPROVED", "roc_auc": roc_auc}

        retrain_and_approve()
