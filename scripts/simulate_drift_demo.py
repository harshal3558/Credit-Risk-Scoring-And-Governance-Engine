"""
Demonstrate live PSI & KS drift detection on simulated incoming borrower traffic
compared against the training baseline (artifacts/train.csv).
Saves results to artifacts/simulated_drift_demo_report.json.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from src.RSGE.monitoring.drift_detector import DriftDetector


def run_simulation(
    train_csv_path: str = os.path.join("artifacts", "train.csv"),
    output_path: str = os.path.join("artifacts", "simulated_drift_demo_report.json"),
) -> dict:
    if not os.path.exists(train_csv_path):
        raise FileNotFoundError(f"Baseline not found: {train_csv_path}. Run python main.py first.")

    ref_df = pd.read_csv(train_csv_path)
    rng = np.random.default_rng(2026)
    n_incoming = 1500

    # Simulate macroeconomic stress: higher utilization, higher repayment delays, lower pay-to-bill
    sim_df = ref_df.sample(n=min(n_incoming, len(ref_df)), random_state=42).copy()
    sim_df.columns = [c.strip().upper().replace(".", "_") for c in sim_df.columns]
    for derived_col in ["AVG_PAY_DELAY", "CREDIT_UTILIZATION", "PAY_TO_BILL_RATIO"]:
        if derived_col in sim_df.columns:
            sim_df.drop(columns=[derived_col], inplace=True)

    for col in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        if col in sim_df.columns:
            sim_df[col] = np.clip(sim_df[col] + rng.integers(1, 3, size=len(sim_df)), -2, 8)
    for col in ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3"]:
        if col in sim_df.columns:
            sim_df[col] = sim_df[col] * rng.uniform(1.35, 1.85, size=len(sim_df))
    for col in ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3"]:
        if col in sim_df.columns:
            sim_df[col] = sim_df[col] * rng.uniform(0.30, 0.65, size=len(sim_df))
    sim_df["CALIBRATED_PD"] = np.clip(rng.normal(0.48, 0.16, size=len(sim_df)), 0.01, 0.99)

    detector = DriftDetector(train_csv_path=train_csv_path, psi_threshold=0.20, ks_p_threshold=0.01)
    report = detector.evaluate(ref_df, sim_df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Simulated Drift Alert Triggered: {report['alert_triggered']}")
    for feat, stats in report["features"].items():
        print(
            f"  {feat:<22} PSI={stats['psi']:.4f}  KS={stats['ks_statistic']:.4f}  "
            f"p={stats['ks_p_value']:.5f}  alert={stats['alert']}"
        )
    if report.get("prediction_score_drift"):
        ps = report["prediction_score_drift"]
        print(
            f"  {'CALIBRATED_PD':<22} PSI={ps['psi']:.4f}  KS={ps['ks_statistic']:.4f}  "
            f"p={ps['ks_p_value']:.5f}  alert={ps['alert']}"
        )
    return report


if __name__ == "__main__":
    run_simulation()
