from flask import Flask, request, render_template, jsonify
from collections import defaultdict, deque
import hmac
import json
import os
import threading
import time
from datetime import datetime, timezone

from src.RSGE.pipelines.prediction_pipeline import CustomData, PredictPipeline, _load_cached
from src.RSGE.utils.audit_logger import AuditLogger

try:
    from prometheus_flask_exporter import PrometheusMetrics
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

application = Flask(__name__)
app = application
audit_logger = AuditLogger()
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS = defaultdict(deque)
_METADATA_CACHE = {"mtime": None, "data": {}}

if PROMETHEUS_AVAILABLE:
    metrics = PrometheusMetrics(app, group_by="endpoint")


def _get_metadata() -> dict:
    path = os.path.join("artifacts", "model_metadata.json")
    if not os.path.exists(path):
        return {}
    mtime = os.path.getmtime(path)
    if _METADATA_CACHE["mtime"] != mtime:
        with open(path, "r", encoding="utf-8") as f:
            _METADATA_CACHE["data"] = json.load(f)
        _METADATA_CACHE["mtime"] = mtime
    return _METADATA_CACHE["data"]


def _check_auth():
    expected_key = os.getenv("RSGE_API_KEY", "").strip()
    if not expected_key:
        return None  # Auth optional in local dev/CI unless RSGE_API_KEY is configured
    provided = request.headers.get("X-API-Key", "").strip()
    if not provided:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected_key):
        return jsonify({"error": "Unauthorized", "message": "Valid API key required"}), 401
    return None


def _check_rate_limit():
    limit = int(os.getenv("RSGE_RATE_LIMIT_PER_MIN", "1000"))
    if limit <= 0:
        return None
    client_ip = request.remote_addr or "unknown"
    now = time.monotonic()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(60.0 - (now - bucket[0])))
            resp = jsonify({"error": "Too Many Requests", "retry_after_seconds": retry_after})
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp
        bucket.append(now)
    return None


def _validate_payload(payload: dict):
    if payload["LIMIT_BAL"] <= 0:
        return "LIMIT_BAL must be positive"
    if not (18 <= payload["AGE"] <= 100):
        return "AGE must be between 18 and 100"
    if payload["SEX"] not in (1, 2):
        return "SEX must be 1 (Male) or 2 (Female)"
    return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')
    else:
        req_data = request.form if request.form else (request.get_json() or {})

        form_data = {
            'LIMIT_BAL': int(req_data.get('LIMIT_BAL', 50000)),
            'SEX': int(req_data.get('SEX', 1)),
            'EDUCATION': int(req_data.get('EDUCATION', 2)),
            'MARRIAGE': int(req_data.get('MARRIAGE', 2)),
            'AGE': int(req_data.get('AGE', 30)),
            'PAY_0': int(req_data.get('PAY_0', 0)),
            'PAY_2': int(req_data.get('PAY_2', 0)),
            'PAY_3': int(req_data.get('PAY_3', 0)),
            'PAY_4': int(req_data.get('PAY_4', 0)),
            'PAY_5': int(req_data.get('PAY_5', 0)),
            'PAY_6': int(req_data.get('PAY_6', 0)),
            'BILL_AMT1': int(req_data.get('BILL_AMT1', 20000)),
            'BILL_AMT2': int(req_data.get('BILL_AMT2', 19000)),
            'BILL_AMT3': int(req_data.get('BILL_AMT3', 18000)),
            'BILL_AMT4': int(req_data.get('BILL_AMT4', 17000)),
            'BILL_AMT5': int(req_data.get('BILL_AMT5', 16000)),
            'BILL_AMT6': int(req_data.get('BILL_AMT6', 15000)),
            'PAY_AMT1': int(req_data.get('PAY_AMT1', 3000)),
            'PAY_AMT2': int(req_data.get('PAY_AMT2', 3000)),
            'PAY_AMT3': int(req_data.get('PAY_AMT3', 3000)),
            'PAY_AMT4': int(req_data.get('PAY_AMT4', 3000)),
            'PAY_AMT5': int(req_data.get('PAY_AMT5', 3000)),
            'PAY_AMT6': int(req_data.get('PAY_AMT6', 3000))
        }
        data = CustomData(**form_data)

        pred_df = data.get_data_as_data_frame()

        predict_pipeline = PredictPipeline()
        explanation = predict_pipeline.predict_with_explanation(pred_df)

        # If client requested JSON (e.g. from fetch/AJAX)
        if request.is_json or request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.headers.get('Accept') == 'application/json':
            return jsonify({
                'status': 'success',
                'results': explanation['prediction_text'],
                'explanation': explanation,
                'form_data': form_data
            })

        return render_template('home.html',
                               results=explanation['prediction_text'],
                               explanation=explanation,
                               form_data=form_data)

@app.route('/api/v1/score', methods=['POST'])
def score_v1():
    auth_err = _check_auth()
    if auth_err is not None:
        return auth_err
    rate_err = _check_rate_limit()
    if rate_err is not None:
        return rate_err

    start_ts = time.perf_counter()
    req_data = request.get_json(silent=True) or request.form.to_dict() or {}

    try:
        payload = {
            'LIMIT_BAL': int(req_data.get('LIMIT_BAL', 50000)),
            'SEX': int(req_data.get('SEX', 1)),
            'EDUCATION': int(req_data.get('EDUCATION', 2)),
            'MARRIAGE': int(req_data.get('MARRIAGE', 2)),
            'AGE': int(req_data.get('AGE', 30)),
            'PAY_0': int(req_data.get('PAY_0', 0)),
            'PAY_2': int(req_data.get('PAY_2', 0)),
            'PAY_3': int(req_data.get('PAY_3', 0)),
            'PAY_4': int(req_data.get('PAY_4', 0)),
            'PAY_5': int(req_data.get('PAY_5', 0)),
            'PAY_6': int(req_data.get('PAY_6', 0)),
            'BILL_AMT1': int(req_data.get('BILL_AMT1', 20000)),
            'BILL_AMT2': int(req_data.get('BILL_AMT2', 19000)),
            'BILL_AMT3': int(req_data.get('BILL_AMT3', 18000)),
            'BILL_AMT4': int(req_data.get('BILL_AMT4', 17000)),
            'BILL_AMT5': int(req_data.get('BILL_AMT5', 16000)),
            'BILL_AMT6': int(req_data.get('BILL_AMT6', 15000)),
            'PAY_AMT1': int(req_data.get('PAY_AMT1', 3000)),
            'PAY_AMT2': int(req_data.get('PAY_AMT2', 3000)),
            'PAY_AMT3': int(req_data.get('PAY_AMT3', 3000)),
            'PAY_AMT4': int(req_data.get('PAY_AMT4', 3000)),
            'PAY_AMT5': int(req_data.get('PAY_AMT5', 3000)),
            'PAY_AMT6': int(req_data.get('PAY_AMT6', 3000)),
        }
    except (TypeError, ValueError) as exc:
        return jsonify({'error': 'Bad Request', 'message': f'Invalid field type: {exc}'}), 400

    validation_err = _validate_payload(payload)
    if validation_err:
        return jsonify({'error': 'Bad Request', 'message': validation_err}), 400

    data = CustomData(**payload)
    pred_df = data.get_data_as_data_frame()

    pipeline = PredictPipeline()
    calibrated_pd = float(pipeline.predict_proba(pred_df)[0])

    meta = _get_metadata()
    threshold = float(meta.get('optimal_threshold', 0.50))
    model_version = str(meta.get('model_version', os.getenv('MODEL_VERSION', 'v1.0.0')))

    decision = int(calibrated_pd >= threshold)

    # Top 3 SHAP risk drivers using cached explainer & preprocessor
    top_reasons = []
    explainer_path = os.path.join('artifacts', 'explainer.pkl')
    preprocessor_path = os.path.join('artifacts', 'preprocessor.pkl')
    if os.path.exists(explainer_path) and os.path.exists(preprocessor_path):
        try:
            explainer = _load_cached(explainer_path)
            preprocessor = _load_cached(preprocessor_path)
            transformed = preprocessor.transform(pred_df)
            shap_vals = explainer.shap_values(transformed)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            row_shap = shap_vals[0]
            feat_names = getattr(preprocessor, 'selected_feature_names_', None) or [
                f'feature_{i}' for i in range(len(row_shap))
            ]
            top_idx = sorted(range(len(row_shap)), key=lambda i: abs(row_shap[i]), reverse=True)[:3]
            top_reasons = [
                {
                    'feature': str(feat_names[i]),
                    'shap_value': round(float(row_shap[i]), 5),
                    'direction': 'increases_risk' if row_shap[i] > 0 else 'reduces_risk',
                }
                for i in top_idx
            ]
        except Exception:
            top_reasons = []

    if not top_reasons:
        explanation = pipeline.predict_with_explanation(pred_df, include_plots=False)
        combined = explanation.get('positive_reasons', []) + explanation.get('negative_reasons', [])
        top_reasons = combined[:3]

    latency_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
    request_id, audit_logged = audit_logger.log_prediction(
        model_version=model_version,
        input_payload=payload,
        calibrated_pd=calibrated_pd,
        decision=decision,
        top_shap_reasons=top_reasons,
        latency_ms=latency_ms,
    )

    return jsonify({
        'request_id': request_id,
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'model_version': model_version,
        'calibrated_pd': round(calibrated_pd, 6),
        'default_probability': round(calibrated_pd, 6),
        'threshold': threshold,
        'decision': decision,
        'top_shap_reasons': top_reasons,
        'top_risk_factors': top_reasons,
        'latency_ms': latency_ms,
        'audit_logged': audit_logged,
    }), 200


@app.route('/health', methods=['GET'])
def health():
    model_ready = os.path.exists(os.path.join('artifacts', 'model.pkl'))
    preprocessor_ready = os.path.exists(os.path.join('artifacts', 'preprocessor.pkl'))
    model_version = os.getenv('MODEL_VERSION', 'v1.0.0')
    metadata_path = os.path.join('artifacts', 'model_metadata.json')
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r', encoding='utf-8') as f:
            model_version = str(json.load(f).get('model_version', model_version))
    return jsonify({
        'status': 'healthy' if (model_ready and preprocessor_ready) else 'degraded',
        'model_loaded': model_ready,
        'preprocessor_loaded': preprocessor_ready,
        'model_version': model_version,
    }), (200 if (model_ready and preprocessor_ready) else 503)


@app.route('/monitoring', methods=['GET'])
def monitoring():
    auth_err = _check_auth()
    if auth_err is not None:
        return auth_err
    drift_path = os.path.join('artifacts', 'drift_report.json')
    gov_path = os.path.join('artifacts', 'governance_report.json')
    payload = {}
    if os.path.exists(drift_path):
        with open(drift_path, 'r', encoding='utf-8') as f:
            payload['drift_report'] = json.load(f)
    if os.path.exists(gov_path):
        with open(gov_path, 'r', encoding='utf-8') as f:
            payload['governance_report'] = json.load(f)
    if not payload:
        return jsonify({'status': 'unavailable', 'message': 'Run python main.py to generate reports.'}), 404
    return jsonify(payload), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)
