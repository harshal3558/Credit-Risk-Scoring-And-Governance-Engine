import json
import os
from datetime import datetime, timezone

from src.RSGE.logger import logging
from src.RSGE.utils import save_object


class ModelApprovalWorkflow:
    """
    Champion/Challenger model approval workflow for RSGE.
    Evaluates a candidate model against governance gates (ROC-AUC, Brier score,
    4/5ths disparate impact) and optional champion non-regression checks before
    promoting it to `artifacts/model.pkl`.
    """

    def __init__(
        self,
        approval_path: str = os.path.join("artifacts", "model_approval.json"),
        champion_metadata_path: str = os.path.join("artifacts", "model_metadata.json"),
    ):
        self.approval_path = approval_path
        self.champion_metadata_path = champion_metadata_path

    def evaluate_and_promote(
        self,
        *,
        candidate_model,
        candidate_metrics: dict,
        fairness_audit: dict,
        model_version: str,
        target_model_path: str = os.path.join("artifacts", "model.pkl"),
        min_roc_auc: float = 0.77,
        max_brier: float = 0.14,
        min_disparate_impact: float = 0.80,
    ) -> dict:
        reasons = []
        roc_auc = float(candidate_metrics.get("roc_auc", 0.0))
        brier = float(candidate_metrics.get("brier_score", 1.0))

        if roc_auc < min_roc_auc:
            reasons.append(f"ROC-AUC {roc_auc:.4f} < {min_roc_auc:.2f}")
        if brier > max_brier:
            reasons.append(f"Brier score {brier:.4f} > {max_brier:.2f}")

        for attr, info in fairness_audit.items():
            if isinstance(info, dict) and "disparate_impact_ratio" in info:
                di = float(info["disparate_impact_ratio"])
                if di < min_disparate_impact:
                    reasons.append(f"{attr} Disparate Impact {di:.4f} < {min_disparate_impact:.2f}")

        champion_roc = None
        if os.path.exists(self.champion_metadata_path):
            try:
                with open(self.champion_metadata_path, "r", encoding="utf-8") as f:
                    champ = json.load(f)
                champion_roc = float(champ.get("test_roc_auc", 0.0))
                if roc_auc < champion_roc - 0.01:
                    reasons.append(
                        f"Challenger ROC-AUC {roc_auc:.4f} regressed >0.01 vs champion {champion_roc:.4f}"
                    )
            except Exception as err:
                logging.warning(f"Could not read champion metadata: {err}")

        approved = len(reasons) == 0
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "status": "APPROVED" if approved else "REJECTED",
            "approved": approved,
            "candidate_roc_auc": round(roc_auc, 4),
            "candidate_brier_score": round(brier, 5),
            "champion_roc_auc": round(champion_roc, 4) if champion_roc is not None else None,
            "rejection_reasons": reasons,
        }

        os.makedirs(os.path.dirname(self.approval_path), exist_ok=True)
        with open(self.approval_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        if approved:
            save_object(file_path=target_model_path, obj=candidate_model)
            logging.info(f"Model {model_version} APPROVED and promoted -> {target_model_path}")
        else:
            logging.error(f"Model {model_version} REJECTED: {reasons}")

        return record
