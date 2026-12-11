from flask import Flask, request, render_template, jsonify
import json
import os
import time
from datetime import datetime, timezone

from src.RSGE.pipelines.prediction_pipeline import CustomData, PredictPipeline
from src.RSGE.utils.audit_logger import AuditLogger
from src.RSGE.utils import load_object

try:
    from prometheus_flask_exporter import PrometheusMetrics
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

application = Flask(__name__)
app = application
audit_logger = AuditLogger()

if PROMETHEUS_AVAILABLE:
    metrics = PrometheusMetrics(app, group_by="endpoint")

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
    start_ts = time.perf_counter()
    req_data = request.get_json(silent=True) or request.form.to_dict() or {}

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

    data = CustomData(**payload)
    pred_df = data.get_data_as_data_frame()

    pipeline = PredictPipeline()
    calibrated_pd = float(pipeline.predict_proba(pred_df)[0])

    threshold = 0.50
    model_version = os.getenv('MODEL_VERSION', 'v1.0.0')
    metadata_path = os.path.join('artifacts', 'model_metadata.json')
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
            threshold = float(meta.get('optimal_threshold', threshold))
            model_version = str(meta.get('model_version', model_version))

    decision = int(calibrated_pd >= threshold)

    # Top 3 SHAP risk drivers if explainer.pkl exists, else fallback to ModelExplainer
    top_reasons = []
    explainer_path = os.path.join('artifacts', 'explainer.pkl')
    preprocessor_path = os.path.join('artifacts', 'preprocessor.pkl')
    if os.path.exists(explainer_path) and os.path.exists(preprocessor_path):
        try:
            explainer = load_object(explainer_path)
            preprocessor = load_object(preprocessor_path)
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
        explanation = pipeline.predict_with_explanation(pred_df)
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
