import json
import os
import numpy as np
import pandas as pd

from application import app
from src.RSGE.components.data_transformation import (
    CorrelationSelector,
    FeatureEngineering,
    MutualInfoSelector,
)
from src.RSGE.components.model_monitering import ModelMonitor


def test_feature_name_propagation():
    """Verify FeatureEngineering -> CorrelationSelector -> MutualInfoSelector preserve exact names."""
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame({
        "LIMIT_BAL": rng.integers(10000, 200000, n),
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.integers(1, 5, n),
        "MARRIAGE": rng.integers(1, 4, n),
        "AGE": rng.integers(22, 60, n),
        "PAY_0": rng.integers(-1, 4, n),
        "PAY_2": rng.integers(-1, 4, n),
        "PAY_3": rng.integers(-1, 4, n),
        "PAY_4": rng.integers(-1, 4, n),
        "PAY_5": rng.integers(-1, 4, n),
        "PAY_6": rng.integers(-1, 4, n),
        "BILL_AMT1": rng.integers(0, 50000, n),
        "BILL_AMT2": rng.integers(0, 50000, n),
        "BILL_AMT3": rng.integers(0, 50000, n),
        "BILL_AMT4": rng.integers(0, 50000, n),
        "BILL_AMT5": rng.integers(0, 50000, n),
        "BILL_AMT6": rng.integers(0, 50000, n),
        "PAY_AMT1": rng.integers(0, 10000, n),
        "PAY_AMT2": rng.integers(0, 10000, n),
        "PAY_AMT3": rng.integers(0, 10000, n),
        "PAY_AMT4": rng.integers(0, 10000, n),
        "PAY_AMT5": rng.integers(0, 10000, n),
        "PAY_AMT6": rng.integers(0, 10000, n),
    })
    y = rng.integers(0, 2, n)

    fe = FeatureEngineering()
    X_fe = fe.fit_transform(df)
    fe_names = fe.get_feature_names_out()
    assert len(fe_names) == X_fe.shape[1]

    cs = CorrelationSelector(threshold=0.90)
    X_cs = cs.fit_transform(X_fe)
    cs_names = cs.get_feature_names_out(fe_names)
    assert len(cs_names) == X_cs.shape[1]

    mi = MutualInfoSelector(k=15, random_state=42)
    X_mi = mi.fit_transform(X_cs, y)
    mi_names = mi.get_feature_names_out(cs_names)
    assert len(mi_names) == X_mi.shape[1] == 15


def test_model_monitor_psi_and_ks():
    """Verify ModelMonitor reports OK on matching distributions and CRITICAL on shifted data."""
    rng = np.random.default_rng(7)
    X_ref = rng.normal(0.0, 1.0, size=(500, 4))
    X_same = rng.normal(0.0, 1.0, size=(500, 4))
    X_shifted = rng.normal(3.0, 1.0, size=(500, 4))

    monitor = ModelMonitor()
    ok_report = monitor.evaluate_drift(X_ref, X_same, feature_names=["f1", "f2", "f3", "f4"], save_report=False)
    assert ok_report["overall_status"] == "OK"

    crit_report = monitor.evaluate_drift(X_ref, X_shifted, feature_names=["f1", "f2", "f3", "f4"], save_report=False)
    assert crit_report["overall_status"] == "CRITICAL"
    assert len(crit_report["critical_features"]) == 4


def test_health_and_monitoring_endpoints():
    """Verify /health and /monitoring endpoints return valid Senior DS governance & drift payloads."""
    client = app.test_client()

    health_res = client.get("/health")
    assert health_res.status_code == 200
    health_data = health_res.get_json()
    assert health_data["status"] == "healthy"

    mon_res = client.get("/monitoring")
    assert mon_res.status_code == 200
    mon_data = mon_res.get_json()
    assert "governance_report" in mon_data
    assert "drift_report" in mon_data
    assert "business_cost_optimization" in mon_data["governance_report"]
    assert "fairness_audit" in mon_data["governance_report"]


def test_api_v1_score_contract():
    """Verify POST /api/v1/score returns calibrated PD, decision, SHAP reasons, and UUID."""
    client = app.test_client()
    payload = {
        "LIMIT_BAL": 50000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 24,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -2,
        "PAY_6": -2,
        "BILL_AMT1": 3913,
        "BILL_AMT2": 3102,
        "BILL_AMT3": 689,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 689,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0,
    }
    res = client.post("/api/v1/score", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert "request_id" in data
    assert 0.0 <= data["calibrated_pd"] <= 1.0
    assert data["default_probability"] == data["calibrated_pd"]
    assert data["decision"] in (0, 1)
    assert isinstance(data["top_shap_reasons"], list)
    assert data["top_risk_factors"] == data["top_shap_reasons"]
    assert len(data["top_shap_reasons"]) <= 3
    assert data["latency_ms"] >= 0.0


def test_drift_detector_evaluation():
    """Verify DriftDetector flags shifted distributions and passes stable ones."""
    from src.RSGE.monitoring.drift_detector import DriftDetector

    rng = np.random.default_rng(123)
    n = 300
    ref_df = pd.DataFrame({
        "LIMIT_BAL": rng.uniform(20000, 200000, n),
        "PAY_0": rng.integers(-1, 2, n),
        "BILL_AMT1": rng.uniform(1000, 20000, n),
        "PAY_AMT1": rng.uniform(500, 5000, n),
        "CALIBRATED_PD": rng.uniform(0.05, 0.30, n),
    })
    shifted_df = pd.DataFrame({
        "LIMIT_BAL": rng.uniform(20000, 200000, n),
        "PAY_0": rng.integers(2, 6, n),
        "BILL_AMT1": rng.uniform(40000, 90000, n),
        "PAY_AMT1": rng.uniform(0, 200, n),
        "CALIBRATED_PD": rng.uniform(0.65, 0.95, n),
    })
    detector = DriftDetector(psi_threshold=0.20, ks_p_threshold=0.01)
    ok = detector.evaluate(ref_df, ref_df.copy())
    assert ok["alert_triggered"] is False
    crit = detector.evaluate(ref_df, shifted_df)
    assert crit["alert_triggered"] is True


def test_api_security_auth_validation_and_rate_limit(monkeypatch):
    """Verify API key authentication, input validation (400), and rate limiting (429)."""
    import application as app_mod

    client = app.test_client()
    valid_payload = {"LIMIT_BAL": 50000, "SEX": 2, "AGE": 28, "PAY_0": 0}

    # 1. API Key enforcement
    monkeypatch.setenv("RSGE_API_KEY", "test-secret-key")
    unauth = client.post("/api/v1/score", json=valid_payload)
    assert unauth.status_code == 401
    bad_auth = client.post("/api/v1/score", json=valid_payload, headers={"X-API-Key": "wrong"})
    assert bad_auth.status_code == 401
    good_auth = client.post("/api/v1/score", json=valid_payload, headers={"X-API-Key": "test-secret-key"})
    assert good_auth.status_code == 200

    # 2. Input validation
    bad_age = client.post(
        "/api/v1/score",
        json={"LIMIT_BAL": 50000, "SEX": 1, "AGE": 12},
        headers={"X-API-Key": "test-secret-key"},
    )
    assert bad_age.status_code == 400

    # 3. Rate limiting
    app_mod._RATE_BUCKETS.clear()
    monkeypatch.setenv("RSGE_RATE_LIMIT_PER_MIN", "2")
    assert client.post("/api/v1/score", json=valid_payload, headers={"X-API-Key": "test-secret-key"}).status_code == 200
    assert client.post("/api/v1/score", json=valid_payload, headers={"X-API-Key": "test-secret-key"}).status_code == 200
    limited = client.post("/api/v1/score", json=valid_payload, headers={"X-API-Key": "test-secret-key"})
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers
    app_mod._RATE_BUCKETS.clear()


def test_subgroup_calibration_and_model_approval(tmp_path):
    """Verify subgroup calibration metrics in GovernanceAuditor and ModelApprovalWorkflow gates."""
    from src.RSGE.components.governance_auditor import GovernanceAuditor
    from src.RSGE.components.model_approval import ModelApprovalWorkflow

    gov_path = "artifacts/governance_report.json"
    with open(gov_path, "r", encoding="utf-8") as f:
        gov = json.load(f)
    sex_groups = gov["fairness_audit"]["SEX"]["groups"]
    for grp in sex_groups.values():
        assert "fnr" in grp
        assert "brier_score" in grp
        assert "calibration_gap" in grp

    wf = ModelApprovalWorkflow(
        approval_path=str(tmp_path / "approval.json"),
        champion_metadata_path=str(tmp_path / "missing_champ.json"),
    )
    rejected = wf.evaluate_and_promote(
        candidate_model=object(),
        candidate_metrics={"roc_auc": 0.71, "brier_score": 0.13},
        fairness_audit={"SEX": {"disparate_impact_ratio": 0.91}},
        model_version="v-test",
        target_model_path=str(tmp_path / "model.pkl"),
    )
    assert rejected["approved"] is False
    assert rejected["status"] == "REJECTED"
    assert not os.path.exists(tmp_path / "model.pkl")

    # Enforce quality gate raises ValueError on low DI
    try:
        GovernanceAuditor.enforce_quality_gate(0.78, {"SEX": {"disparate_impact_ratio": 0.65}})
        assert False, "Expected ValueError"
    except ValueError:
        pass
