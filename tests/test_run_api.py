"""앱용 API. 시험용 PostgreSQL(TEST_DATABASE_URL)이 있어야 돈다."""

from datetime import date
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text

from app.api.assistant import get_backend, get_embedder, get_model
from app.clients import BackendError
from app.clients.fake import FakeBackend
from app.db.models import OutboxEvent, Run, Setting
from app.db.session import get_checkpointer, get_sessions
from app.main import app
from app.services.latest import split_shortfall
from tests.test_agent_loop import FakeModel, calls, finish
from tests.test_runs import start

BASE = "/api/v1/assistant"
ME = {"X-User-Id": "7", "X-Trace-Id": "trace-1"}
READ = calls(
    ("list_my_contracts", {}),
    ("get_installments", {"contract_id": 1}),
    ("get_cashflow_summary", {}),
)


@pytest.fixture
def backend():
    return FakeBackend()


@pytest.fixture
def client(sessions, checkpointer, backend):
    app.dependency_overrides = {
        get_sessions: lambda: sessions,
        get_checkpointer: lambda: checkpointer,
        get_backend: lambda: backend,
        get_model: lambda: FakeModel(messages=iter([READ, *finish()])),
        get_embedder: lambda: None,
    }
    yield TestClient(app, headers=ME, raise_server_exceptions=False)
    app.dependency_overrides = {}


@pytest.fixture
def on(client):
    client.put(f"{BASE}/settings", json={"enabled": True, "consentVersion": "v1"})
    return client


def run(client, *contract_ids, key=None):
    headers = {"Idempotency-Key": str(key or uuid4())}
    return client.post(f"{BASE}/runs", json={"contractIds": contract_ids or [1]}, headers=headers)


def error(response) -> tuple[int, str]:
    return response.status_code, response.json()["code"]


def test_button_to_draft(on):
    key = uuid4()
    started = run(on, key=key)
    assert started.status_code == 202
    assert started.json()["status"] == "RUNNING"

    view = on.get(f"{BASE}/runs/latest").json()
    assert view["assistantEnabled"] is True
    assert view["run"]["runId"] == started.json()["runId"]
    assert (view["run"]["status"], view["run"]["contractIds"]) == ("SUCCEEDED", [1])
    [item] = view["draft"]["items"]
    assert (item["contractId"], item["checked"], len(item["after"])) == (1, True, 3)
    assert view["draft"]["checks"] == {"totalSame": True, "lastDateSame": True, "payable": True}
    [contract] = view["contracts"]
    assert (contract["statusLine"], contract["selectable"]) == ("3만원 모자람", True)
    assert contract["shortfall"] == {"date": "2027-02-28", "lacking": 30000}

    # 같은 요청을 다시 보내면 새로 짜지 않고 처음 실행을 돌려준다
    assert run(on, key=key).json() == {"runId": started.json()["runId"], "status": "SUCCEEDED"}


def test_no_shortfall_ends_without_model(on, backend, sessions):
    backend.balance[7] = 10_000_000
    assert run(on).json()["status"] == "SUCCEEDED"
    view = on.get(f"{BASE}/runs/latest").json()
    assert (view["run"]["noShortfall"], view["draft"]) == (True, None)
    with sessions() as session:
        assert session.scalar(select(Run.model_calls)) == 0


def test_run_is_refused(client, backend, sessions):
    assert error(run(client)) == (422, "CONSENT_REQUIRED")
    client.put(f"{BASE}/settings", json={"enabled": True, "consentVersion": "v1"})
    assert error(run(client, 1, 2)) == (409, "CONTRACT_NOT_SELECTABLE")  # 남의 계약
    backend.contracts[7][0]["pendingChange"] = {"changeId": 5}
    assert error(run(client)) == (409, "CONTRACT_NOT_SELECTABLE")
    assert client.get(f"{BASE}/runs/latest").json()["contracts"][0]["selectable"] is False
    backend.contracts[7][0]["pendingChange"] = None
    start(sessions)
    assert error(run(client)) == (409, "RUN_IN_PROGRESS")


def test_failures_use_common_error_shape(on, backend):
    bad = on.post(f"{BASE}/runs", json={"contractIds": []}, headers={"Idempotency-Key": "x"})
    body = bad.json()
    assert bad.status_code == 400
    assert set(body) == {"code", "message", "fieldErrors", "details", "traceId"}
    assert {f["field"] for f in body["fieldErrors"]} == {"contractIds", "idempotency-key"}
    assert body["traceId"] == "trace-1"
    no_user = TestClient(app).get(f"{BASE}/settings")
    assert error(no_user) == (401, "UNAUTHENTICATED")
    assert error(on.get("/nope")) == (404, "NOT_FOUND")

    def broken(user_id):
        raise BackendError("UPSTREAM_UNAVAILABLE", retryable=True)

    backend.borrowed_contracts = broken
    assert error(run(on)) == (503, "UPSTREAM_UNAVAILABLE")
    backend.borrowed_contracts = lambda user_id: 1 / 0
    assert error(run(on)) == (500, "INTERNAL_ERROR")


def test_missing_model_setting_leaves_no_run(on, sessions):
    def missing():
        raise RuntimeError("OPENAI_MODEL")

    app.dependency_overrides[get_model] = missing
    assert error(run(on)) == (500, "INTERNAL_ERROR")
    with sessions() as session:
        assert session.scalar(select(func.count(Run.id))) == 0


def test_stop(on, sessions):
    run_id = start(sessions)
    with sessions() as session:
        path = f"{BASE}/runs/{session.get(Run, run_id).run_id}/stop"
    assert error(on.post(path, headers={"X-User-Id": "8"})) == (404, "RUN_NOT_FOUND")
    assert on.post(path).json()["status"] == "FAILED"
    again = on.post(path)
    assert error(again) == (409, "INVALID_STATE")
    assert again.json()["details"] == {"status": "FAILED"}
    assert on.get(f"{BASE}/runs/latest").json()["run"]["errorCode"] == "STOPPED_BY_USER"
    with sessions() as session:
        assert session.scalar(select(func.count(OutboxEvent.id))) == 0


def test_discard(on):
    run(on)
    draft_id = on.get(f"{BASE}/runs/latest").json()["draft"]["draftId"]
    path = f"{BASE}/drafts/{draft_id}/discard"
    assert error(on.post(path, headers={"X-User-Id": "8"})) == (404, "DRAFT_NOT_FOUND")
    assert on.post(path).json() == {"status": "DISCARDED"}
    again = on.post(path)
    assert error(again) == (409, "INVALID_STATE")
    assert again.json()["details"] == {"status": "DISCARDED"}
    assert on.get(f"{BASE}/runs/latest").json()["draft"]["status"] == "DISCARDED"


def test_settings(client, backend, sessions):
    path = f"{BASE}/settings"
    assert client.get(path).json() == {"enabled": False, "consentVersion": None}
    assert error(client.put(path, json={"enabled": True})) == (422, "CONSENT_REQUIRED")
    for version in ("v1", "v2"):
        changed = client.put(path, json={"enabled": True, "consentVersion": version})
        assert changed.json() == {"enabled": True, "consentVersion": version}

    run_id = start(sessions)
    with sessions.begin() as session:
        session.execute(
            text(
                "INSERT INTO tb_asst_mmry_m (mbr_sn, tpc_cd, qstn_cn, vl) "
                "VALUES (7, 'T', '질문', '답'), (8, 'T', '질문', '답')"
            )
        )

    assert client.put(path, json={"enabled": False}).json()["enabled"] is False
    with sessions() as session:
        assert session.get(Run, run_id).error_code == "STOPPED_BY_USER"
        assert session.scalar(select(Setting.version)) == 2
        # 내 기억만 지운다
        assert session.scalars(text("SELECT mbr_sn FROM tb_asst_mmry_m")).all() == [8]

    def never(user_id):
        raise AssertionError("동의 없이 읽었다")

    backend.borrowed_contracts = never
    off = client.get(f"{BASE}/runs/latest").json()
    assert (off["assistantEnabled"], off["run"], off["contracts"]) == (False, None, [])


def test_shortfall_goes_to_later_dues_first():
    dues = [("2027-01-31", 1, 50), ("2027-02-10", 2, 100), ("2027-02-28", 1, 30)]
    today = date(2027, 2, 21)
    assert split_shortfall({"month": "2027-02", "amount": 60}, dues, today) == {
        1: {"date": "2027-02-28", "lacking": 30},
        2: {"date": "2027-02-10", "lacking": 30},
    }
