import json
import os
import sys
from datetime import datetime, timezone
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score

from src.RSGE.exception import CustomException
from src.RSGE.logger import logging
from src.RSGE.utils import save_object

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class GovernanceAuditor:
    """
    Fintech Model Risk Management (MRM) auditor:
      - 4/5ths rule disparate impact & equal opportunity fairness audit
      - SHAP TreeExplainer serialization for real-time top-3 risk drivers
      - Model metadata & governance report persistence
      - MLflow experiment & artifact logging
    """

    def __init__(
        self,
        explainer_path: str = os.path.join("artifacts", "explainer.pkl"),
        metadata_path: str = os.path.join("artifacts", "model_metadata.json"),
        governance_report_path: str = os.path.join("artifacts", "governance_report.json"),
    ):
        self.explainer_path = explainer_path
        self.metadata_path = metadata_path
        self.governance_report_path = governance_report_path

    @staticmethod
    def audit_fairness(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray = None,
        test_csv_path: str = os.path.join("artifacts", "test.csv"),
    ) -> dict:
        """
        Compute Selection Rate, Error Rates (TPR, FPR, FNR, Precision, F1), and
        Subgroup Calibration (Brier score, mean predicted PD vs actual default rate)
        across protected slices (SEX, AGE_GROUP) on the untouched test set.
        Flags any group whose selection rate ratio falls outside [0.80, 1.25].
        """
        if not os.path.exists(test_csv_path):
            return {"status": "skipped", "reason": f"{test_csv_path} not found"}

        test_df = pd.read_csv(test_csv_path)
        test_df.columns = [c.strip().upper().replace(".", "_") for c in test_df.columns]
        if len(test_df) != len(y_true):
            return {"status": "skipped", "reason": "row count mismatch with test.csv"}

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        y_prob_arr = np.asarray(y_prob) if y_prob is not None else None

        groups = {}
        if "SEX" in test_df.columns:
            groups["SEX"] = test_df["SEX"].map({1: "Male", 2: "Female"}).fillna("Other")
        if "AGE" in test_df.columns:
            groups["AGE_GROUP"] = pd.Series(
                np.where(test_df["AGE"] < 30, "Youth (<30)", "Adult (>=30)"),
                index=test_df.index,
            )

        audit = {}
        for attr, series in groups.items():
            attr_metrics = {}
            selection_rates = []
            tprs = []
            fprs = []
            cal_gaps = []
            for grp_val in sorted(pd.Series(series).unique()):
                mask = np.asarray(series) == grp_val
                if mask.sum() == 0:
                    continue
                yt = y_true[mask]
                yp = y_pred[mask]
                sel_rate = float(np.mean(yp == 1))
                actual_rate = float(np.mean(yt == 1))
                tpr = float(recall_score(yt, yp, zero_division=0))
                prec = float(precision_score(yt, yp, zero_division=0))
                f1 = float(f1_score(yt, yp, zero_division=0))
                tn = float(np.sum((yt == 0) & (yp == 0)))
                fp = float(np.sum((yt == 0) & (yp == 1)))
                fpr = fp / max(1.0, fp + tn)
                fnr = 1.0 - tpr
                selection_rates.append(sel_rate)
                tprs.append(tpr)
                fprs.append(fpr)

                grp_entry = {
                    "count": int(mask.sum()),
                    "actual_default_rate": round(actual_rate, 4),
                    "positive_rate": round(sel_rate, 4),
                    "tpr_recall": round(tpr, 4),
                    "fpr": round(fpr, 4),
                    "fnr": round(fnr, 4),
                    "precision": round(prec, 4),
                    "f1": round(f1, 4),
                }
                if y_prob_arr is not None:
                    ypr = y_prob_arr[mask]
                    mean_pd = float(np.mean(ypr))
                    cal_gap = mean_pd - actual_rate
                    cal_gaps.append(abs(cal_gap))
                    grp_entry["mean_predicted_pd"] = round(mean_pd, 4)
                    grp_entry["calibration_gap"] = round(cal_gap, 4)
                    grp_entry["brier_score"] = round(float(brier_score_loss(yt, ypr)), 5)

                attr_metrics[str(grp_val)] = grp_entry

            di_ratio = (
                round(min(selection_rates) / max(selection_rates), 4)
                if selection_rates and max(selection_rates) > 0
                else 1.0
            )
            flagged_outside_band = not (0.80 <= di_ratio <= 1.25)
            audit[attr] = {
                "disparate_impact_ratio": di_ratio,
                "four_fifths_rule_pass": bool(not flagged_outside_band),
                "flagged": flagged_outside_band,
                "equal_opportunity_diff": round(max(tprs) - min(tprs), 4) if tprs else 0.0,
                "fpr_diff": round(max(fprs) - min(fprs), 4) if fprs else 0.0,
                "max_calibration_gap": round(max(cal_gaps), 4) if cal_gaps else None,
                "groups": attr_metrics,
            }

        return audit

    def build_and_save_explainer(self, base_model):
        """
        Initialize shap.TreeExplainer on the base tree model and serialize to artifacts/explainer.pkl.
        """
        if not SHAP_AVAILABLE:
            logging.warning("SHAP not installed; skipping TreeExplainer serialization.")
            return None

        try:
            explainer = shap.TreeExplainer(base_model)
            os.makedirs(os.path.dirname(self.explainer_path), exist_ok=True)
            save_object(file_path=self.explainer_path, obj=explainer)
            logging.info(f"SHAP TreeExplainer saved -> {self.explainer_path}")
            return explainer
        except Exception as err:
            logging.warning(f"SHAP TreeExplainer unavailable for {type(base_model).__name__}: {err}")
            return None

    def save_reports(
        self,
        *,
        best_model_name: str,
        model_version: str,
        validation_leaderboard: dict,
        brier_before: float,
        brier_after: float,
        fn_cost: float,
        fp_cost: float,
        optimal_threshold: float,
        cost_opt: float,
        cost_default: float,
        cost_savings_pct: float,
        test_metrics: dict,
        fairness_audit: dict,
    ) -> dict:
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        governance_report = {
            "timestamp_utc": timestamp_utc,
            "model_version": model_version,
            "best_model": best_model_name,
            "validation_leaderboard_roc_auc": {
                k: round(float(v), 4)
                for k, v in sorted(validation_leaderboard.items(), key=lambda x: -x[1])
            },
            "calibration": {
                "brier_before": round(brier_before, 5) if brier_before is not None else None,
                "brier_after": round(brier_after, 5) if brier_after is not None else None,
            },
            "business_cost_optimization": {
                "fn_cost": fn_cost,
                "fp_cost": fp_cost,
                "optimal_threshold": round(optimal_threshold, 3),
                "test_expected_cost_at_optimal": round(cost_opt, 4),
                "test_expected_cost_at_0_50": round(cost_default, 4),
                "cost_reduction_pct": round(cost_savings_pct, 2),
            },
            "untouched_test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
            "fairness_audit": fairness_audit,
        }

        os.makedirs(os.path.dirname(self.governance_report_path), exist_ok=True)
        with open(self.governance_report_path, "w", encoding="utf-8") as f:
            json.dump(governance_report, f, indent=2)

        metadata = {
            "model_version": model_version,
            "best_model": best_model_name,
            "optimal_threshold": round(float(optimal_threshold), 4),
            "fn_cost": fn_cost,
            "fp_cost": fp_cost,
            "brier_before": round(brier_before, 5) if brier_before is not None else None,
            "brier_after": round(brier_after, 5) if brier_after is not None else None,
            "test_roc_auc": round(float(test_metrics.get("roc_auc", 0.0)), 4),
            "test_pr_auc": round(float(test_metrics.get("pr_auc", 0.0)), 4),
            "test_brier_score": round(float(test_metrics.get("brier_score", 0.0)), 4),
            "timestamp_utc": timestamp_utc,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logging.info(f"Governance report saved -> {self.governance_report_path}")
        logging.info(f"Model metadata saved -> {self.metadata_path}")
        return governance_report

    @staticmethod
    def enforce_quality_gate(
        roc_auc: float,
        fairness_audit: dict,
        min_roc_auc: float = 0.77,
        min_disparate_impact: float = 0.80,
    ) -> None:
        """
        Automated pre-deployment governance gate:
        Raises ValueError if test ROC-AUC < 0.77 or any Disparate Impact ratio < 0.80.
        """
        if roc_auc < min_roc_auc:
            raise ValueError(
                f"Governance gate failed: test ROC-AUC {roc_auc:.4f} < {min_roc_auc:.2f}"
            )
        for attr, info in fairness_audit.items():
            if isinstance(info, dict) and "disparate_impact_ratio" in info:
                di = float(info["disparate_impact_ratio"])
                if di < min_disparate_impact:
                    raise ValueError(
                        f"Governance gate failed: {attr} Disparate Impact {di:.4f} < {min_disparate_impact:.2f}"
                    )
        logging.info("Governance quality gate passed (ROC-AUC >= 0.77 & Disparate Impact >= 0.80).")

    def log_to_mlflow(
        self,
        *,
        calibrated_model,
        best_model_name: str,
        model_report: dict,
        test_metrics: dict,
        optimal_threshold: float,
        cost_savings_pct: float,
        explainer=None,
        X_sample: np.ndarray = None,
    ):
        dagshub_token = os.getenv("DAGSHUB_USER_TOKEN")
        mlflow_uri = os.getenv("MLFLOW_TRACKING_URI")
        if not (MLFLOW_AVAILABLE and (dagshub_token or mlflow_uri)):
            logging.info("MLflow tracking skipped — set MLFLOW_TRACKING_URI or DAGSHUB_USER_TOKEN to enable.")
            return

        try:
            os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
            if mlflow_uri:
                mlflow.set_tracking_uri(mlflow_uri)
            elif dagshub_token:
                import dagshub
                mlflow.set_registry_uri(
                    "https://dagshub.com/harshal3558/Credit-Card-Default-Prediction.mlflow"
                )
                dagshub.init(
                    repo_owner="harshal3558",
                    repo_name="Credit-Card-Default-Prediction",
                    mlflow=True,
                )

            tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme
            with mlflow.start_run():
                for mname, mscore in model_report.items():
                    mlflow.log_metric(f"val_roc_auc_{mname.replace(' ', '_')}", mscore)
                for mkey, mval in test_metrics.items():
                    mlflow.log_metric(f"test_{mkey}", mval)
                mlflow.log_metric("optimal_threshold", optimal_threshold)
                mlflow.log_metric("cost_reduction_pct", cost_savings_pct)
                mlflow.log_param("best_model_name", best_model_name)

                if os.path.exists(self.governance_report_path):
                    mlflow.log_artifact(self.governance_report_path)

                if explainer is not None and X_sample is not None and SHAP_AVAILABLE:
                    try:
                        import matplotlib
                        matplotlib.use("Agg")
                        import matplotlib.pyplot as plt

                        shap_values = explainer.shap_values(X_sample[:200])
                        plt.figure()
                        shap.summary_plot(shap_values, X_sample[:200], show=False)
                        plot_path = os.path.join("artifacts", "shap_summary.png")
                        plt.savefig(plot_path, bbox_inches="tight", dpi=120)
                        plt.close()
                        mlflow.log_artifact(plot_path)
                    except Exception as shap_plot_err:
                        logging.warning(f"SHAP summary plot logging skipped: {shap_plot_err}")

                if tracking_url_type_store != "file":
                    mlflow.sklearn.log_model(
                        calibrated_model, "model", registered_model_name=best_model_name
                    )
                else:
                    mlflow.sklearn.log_model(calibrated_model, "model")

            logging.info("MLflow experiment logged successfully.")
        except Exception as mlflow_err:
            logging.warning(f"MLflow tracking skipped: {mlflow_err}")
