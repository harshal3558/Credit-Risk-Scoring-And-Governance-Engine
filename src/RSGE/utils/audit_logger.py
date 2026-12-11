import json
import os
import uuid
from datetime import datetime, timezone

from src.RSGE.logger import logging

try:
    import psycopg2
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False


class AuditLogger:
    """
    Immutable PostgreSQL audit logger for RSGE scoring requests.
    Writes each scored request to `prediction_audit` with UUID, timestamp,
    model_version, input_payload (JSONB), calibrated_pd, decision,
    top_shap_reasons (JSONB), and latency_ms.
    """

    CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS prediction_audit (
        request_id UUID PRIMARY KEY,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        model_version VARCHAR(64) NOT NULL,
        input_payload JSONB NOT NULL,
        calibrated_pd DOUBLE PRECISION NOT NULL,
        decision INTEGER NOT NULL,
        top_shap_reasons JSONB NOT NULL,
        latency_ms DOUBLE PRECISION NOT NULL
    );
    """

    INSERT_AUDIT_SQL = """
    INSERT INTO prediction_audit (
        request_id, timestamp, model_version, input_payload,
        calibrated_pd, decision, top_shap_reasons, latency_ms
    ) VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s);
    """

    def __init__(self, dsn: str = None):
        self.dsn = dsn or os.getenv("DATABASE_URL") or self._build_dsn_from_env()
        self._table_verified = False

    @staticmethod
    def _build_dsn_from_env() -> str:
        host = os.getenv("POSTGRES_HOST")
        if not host:
            return ""
        port = os.getenv("POSTGRES_PORT", "5432")
        db = os.getenv("POSTGRES_DB", "rsge")
        user = os.getenv("POSTGRES_USER", "airflow")
        password = os.getenv("POSTGRES_PASSWORD", "airflow")
        return f"postgresql://{user}:{password}@{host}:{port}/{db}"

    def _get_connection(self):
        if not PSYCOPG2_AVAILABLE or not self.dsn:
            return None
        return psycopg2.connect(self.dsn, connect_timeout=3)

    def ensure_table(self) -> bool:
        conn = self._get_connection()
        if conn is None:
            return False
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(self.CREATE_TABLE_SQL)
            self._table_verified = True
            return True
        except Exception as err:
            logging.warning(f"Audit table initialization skipped: {err}")
            return False
        finally:
            conn.close()

    def log_prediction(
        self,
        *,
        model_version: str,
        input_payload: dict,
        calibrated_pd: float,
        decision: int,
        top_shap_reasons: list,
        latency_ms: float,
        request_id: str = None,
    ) -> tuple[str, bool]:
        req_id = request_id or str(uuid.uuid4())
        ts = datetime.now(timezone.utc)

        if not self._table_verified and self.dsn and PSYCOPG2_AVAILABLE:
            self.ensure_table()

        conn = None
        try:
            conn = self._get_connection()
            if conn is None:
                return req_id, False
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        self.INSERT_AUDIT_SQL,
                        (
                            req_id,
                            ts,
                            str(model_version),
                            json.dumps(input_payload),
                            float(calibrated_pd),
                            int(decision),
                            json.dumps(top_shap_reasons),
                            float(latency_ms),
                        ),
                    )
            return req_id, True
        except Exception as err:
            logging.warning(f"PostgreSQL audit write skipped for {req_id}: {err}")
            return req_id, False
        finally:
            if conn is not None:
                conn.close()
