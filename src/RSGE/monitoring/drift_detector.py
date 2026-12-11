import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.RSGE.components.model_monitering import ModelMonitor
from src.RSGE.logger import logging

try:
    import psycopg2
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False


class DriftDetector:
    """
    Production drift detector comparing the last 7 days of PostgreSQL
    `prediction_audit` records against the training baseline (`artifacts/train.csv`).
    Computes PSI for key engineered features (CREDIT_UTILIZATION, AVG_PAY_DELAY,
    PAY_TO_BILL_RATIO) and calibrated PD scores, plus a two-sample KS test.
    """

    MONITORED_FEATURES = ["CREDIT_UTILIZATION", "AVG_PAY_DELAY", "PAY_TO_BILL_RATIO"]

    def __init__(
        self,
        train_csv_path: str = os.path.join("artifacts", "train.csv"),
        report_path: str = os.path.join("artifacts", "live_drift_report.json"),
        psi_threshold: float = 0.20,
        ks_p_threshold: float = 0.01,
    ):
        self.train_csv_path = train_csv_path
        self.report_path = report_path
        self.psi_threshold = psi_threshold
        self.ks_p_threshold = ks_p_threshold

    @staticmethod
    def _derive_features(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.columns = [c.strip().upper().replace(".", "_") for c in out.columns]
        pay_cols = [c for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] if c in out.columns]
        bill_cols = [c for c in [f"BILL_AMT{i}" for i in range(1, 7)] if c in out.columns]
        pay_amt_cols = [c for c in [f"PAY_AMT{i}" for i in range(1, 7)] if c in out.columns]

        if "AVG_PAY_DELAY" not in out.columns and pay_cols:
            out["AVG_PAY_DELAY"] = out[pay_cols].mean(axis=1)
        if "CREDIT_UTILIZATION" not in out.columns and "BILL_AMT1" in out.columns and "LIMIT_BAL" in out.columns:
            out["CREDIT_UTILIZATION"] = out["BILL_AMT1"] / (out["LIMIT_BAL"] + 1e-5)
        if "PAY_TO_BILL_RATIO" not in out.columns and bill_cols and pay_amt_cols:
            total_bill = out[bill_cols].sum(axis=1)
            total_pay = out[pay_amt_cols].sum(axis=1)
            out["PAY_TO_BILL_RATIO"] = total_pay / (total_bill + 1e-5)
        return out

    def fetch_recent_audit_rows(self, dsn: str = None, days: int = 7) -> pd.DataFrame:
        conn_str = dsn or os.getenv("DATABASE_URL")
        if not conn_str:
            host = os.getenv("POSTGRES_HOST")
            if host:
                port = os.getenv("POSTGRES_PORT", "5432")
                db = os.getenv("POSTGRES_DB", "rsge")
                user = os.getenv("POSTGRES_USER", "airflow")
                password = os.getenv("POSTGRES_PASSWORD", "airflow")
                conn_str = f"postgresql://{user}:{password}@{host}:{port}/{db}"

        if not (PSYCOPG2_AVAILABLE and conn_str):
            logging.warning("PostgreSQL connection unavailable; returning empty audit frame.")
            return pd.DataFrame()

        query = """
        SELECT input_payload, calibrated_pd
        FROM prediction_audit
        WHERE timestamp >= NOW() - (%s * INTERVAL '1 day');
        """
        conn = psycopg2.connect(conn_str, connect_timeout=5)
        try:
            with conn.cursor() as cur:
                cur.execute(query, (int(days),))
                rows = cur.fetchall()
            records = []
            for payload, pd_score in rows:
                item = dict(payload) if isinstance(payload, dict) else json.loads(payload)
                item["CALIBRATED_PD"] = float(pd_score)
                records.append(item)
            return pd.DataFrame(records)
        finally:
            conn.close()

    def evaluate(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict:
        ref = self._derive_features(ref_df)
        cur = self._derive_features(cur_df)

        feature_metrics = {}
        alert_triggered = False

        for feat in self.MONITORED_FEATURES:
            if feat in ref.columns and feat in cur.columns:
                psi = ModelMonitor.compute_psi(ref[feat].to_numpy(), cur[feat].to_numpy())
                ks_res = ks_2samp(ref[feat].to_numpy(), cur[feat].to_numpy())
                ks_stat, ks_p = float(ks_res.statistic), float(ks_res.pvalue)
                breached = bool(psi >= self.psi_threshold or ks_p < self.ks_p_threshold)
                if breached:
                    alert_triggered = True
                feature_metrics[feat] = {
                    "psi": round(psi, 5),
                    "ks_statistic": round(ks_stat, 5),
                    "ks_p_value": round(ks_p, 5),
                    "alert": breached,
                }

        score_metrics = {}
        if "CALIBRATED_PD" in cur.columns:
            ref_scores = (
                ref["CALIBRATED_PD"].to_numpy()
                if "CALIBRATED_PD" in ref.columns
                else ref["DEFAULT_PAYMENT_NEXT_MONTH"].to_numpy()
                if "DEFAULT_PAYMENT_NEXT_MONTH" in ref.columns
                else None
            )
            if ref_scores is not None:
                cur_scores = cur["CALIBRATED_PD"].to_numpy()
                psi = ModelMonitor.compute_psi(ref_scores, cur_scores)
                ks_res = ks_2samp(ref_scores, cur_scores)
                ks_stat, ks_p = float(ks_res.statistic), float(ks_res.pvalue)
                breached = bool(psi >= self.psi_threshold or ks_p < self.ks_p_threshold)
                if breached:
                    alert_triggered = True
                score_metrics = {
                    "psi": round(psi, 5),
                    "ks_statistic": round(ks_stat, 5),
                    "ks_p_value": round(ks_p, 5),
                    "alert": breached,
                }

        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "reference_samples": int(len(ref)),
            "current_samples": int(len(cur)),
            "alert_triggered": alert_triggered,
            "thresholds": {
                "psi_max": self.psi_threshold,
                "ks_p_min": self.ks_p_threshold,
            },
            "features": feature_metrics,
            "prediction_score_drift": score_metrics,
        }
        return report

    def run_7day_audit(self, dsn: str = None, days: int = 7) -> dict:
        if not os.path.exists(self.train_csv_path):
            raise FileNotFoundError(f"Training baseline not found at {self.train_csv_path}")

        ref_df = pd.read_csv(self.train_csv_path)
        cur_df = self.fetch_recent_audit_rows(dsn=dsn, days=days)
        if cur_df.empty:
            report = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": "no_recent_predictions",
                "alert_triggered": False,
                "current_samples": 0,
            }
        else:
            report = self.evaluate(ref_df, cur_df)

        os.makedirs(os.path.dirname(self.report_path), exist_ok=True)
        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return report
