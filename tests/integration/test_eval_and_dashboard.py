"""Smoke test for the read-only /eval endpoint -- serializes whatever's in
the DB. No eval run is ever created in this test DB (only
tests/integration/test_enroll_verify.py writes to it, and that never
touches eval_runs), so the empty-list case is reliably testable regardless
of test execution order.
"""

from fastapi.testclient import TestClient

from app.api.main import app


def test_eval_endpoint_empty_db() -> None:
    with TestClient(app) as client:
        response = client.get("/eval")

        assert response.status_code == 200
        assert response.json() == []
