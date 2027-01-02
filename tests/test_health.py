from fastapi.testclient import TestClient

from app import main
from app.core.config import Settings
from app.main import app


def test_health():
    res = TestClient(app).get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "UP"}


def test_missing_settings_are_logged_by_name(monkeypatch, caplog):
    given = {"openai_api_key": "k", "openai_model": "", "service_token": "", "fake_data": False}
    empty = {"admin_database_url": "", "kafka_bootstrap_servers": "", "langsmith_api_key": ""}
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, **given, **empty))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert "OPENAI_MODEL, SERVICE_TOKEN" in caplog.text
    assert "OPENAI_API_KEY" not in caplog.text
