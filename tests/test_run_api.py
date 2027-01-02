"""앱용 API. 시험용 PostgreSQL(TEST_DATABASE_URL)이 있어야 돈다."""

import time
from datetime import UTC, date, datetime
from threading import Thread
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select, text

from app.api.assistant import get_backend, get_embedder, get_model
from app.clients import BackendError
from app.clients.fake import FakeBackend
from app.db.models import Draft, OutboxEvent, Run, Setting
from app.db.session import get_checkpointer, get_sessions
from app.main import app
from app.schemas.events import ChangeAnswered
from app.services.cashflow import short_contracts
from app.services.events import record_answer
from tests.test_agent_loop import POSTPONE_LATE, TEXT, FakeModel, calls, finish, save, schedule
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
    assert contract["pendingChangeStatus"] is None
    assert contract["shortfall"] == {
        "date": "2027-02-28",
        "needed": 100_000,
        "balance": 70_000,
        "lacking": 30_000,
    }
    assert contract["shortfallUnknown"] is False

    # 같은 요청을 다시 보내면 새로 짜지 않고 처음 실행을 돌려준다
    assert run(on, key=key).json() == {"runId": started.json()["runId"], "status": "SUCCEEDED"}


def test_no_shortfall_ends_without_model(on, backend, sessions):
    backend.balance[7] = 10_000_000
    assert run(on).json()["status"] == "SUCCEEDED"
    view = on.get(f"{BASE}/runs/latest").json()
    assert (view["run"]["noShortfall"], view["draft"]) == (True, None)
    with sessions() as session:
        assert session.scalar(select(Run.model_calls)) == 0


def test_last_installment_is_refused_without_model(on, backend, sessions):
    del backend.installments[1][1]  # 2/28에 낼 마지막 회차만 남았고 3만원이 모자란다
    refused = run(on)
    assert error(refused) == (409, "CONTRACT_NOT_SELECTABLE")
    assert refused.json()["details"] == {"reason": "LAST_INSTALLMENT"}
    with sessions() as session:
        assert session.scalar(select(func.count(Run.id))) == 0


def test_run_is_refused(client, backend, sessions):
    assert error(run(client)) == (422, "CONSENT_REQUIRED")
    client.put(f"{BASE}/settings", json={"enabled": True, "consentVersion": "v1"})
    assert error(run(client, 1, 2)) == (409, "CONTRACT_NOT_SELECTABLE")  # 남의 계약
    backend.contracts[7][0]["pendingChange"] = {"changeId": 5, "status": "ACCEPTED"}
    assert error(run(client)) == (409, "CONTRACT_NOT_SELECTABLE")
    contract = client.get(f"{BASE}/runs/latest").json()["contracts"][0]
    assert (contract["selectable"], contract["pendingChangeStatus"]) == (False, "ACCEPTED")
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


def drafts(sessions) -> list[tuple[str, bool, bool, bool]]:
    with sessions() as session:
        found = session.scalars(select(Draft).order_by(Draft.id))
        return [(d.status, d.sum_same, d.last_day_same, d.payable) for d in found]


def revise(client, *replies, text="더 미뤄 줘", key=None, draft_id=None):
    """요청안이 없으면 하나 만들고 다시 부탁한다. replies는 다시 부탁한 실행에서 LLM이 할 답."""
    if draft_id is None:
        run(client)
        draft_id = client.get(f"{BASE}/runs/latest").json()["draft"]["draftId"]
    app.dependency_overrides[get_model] = lambda: FakeModel(messages=iter([READ, *replies]))
    headers = {"Idempotency-Key": str(key or uuid4())}
    path = f"{BASE}/drafts/{draft_id}/revise"
    return client.post(path, json={"text": text}, headers=headers), draft_id


def test_revise_replaces_the_draft(on, sessions):
    key, text = uuid4(), "3월 5일로 나눠 줘 123456789012"
    started, base = revise(on, *finish(), text=text, key=key)
    assert (started.status_code, started.json()["status"]) == (202, "RUNNING")
    view = on.get(f"{BASE}/runs/latest").json()
    assert (view["run"]["status"], view["draft"]["status"]) == ("SUCCEEDED", "READY")
    assert view["draft"]["draftId"] != base
    assert [d[0] for d in drafts(sessions)] == ["DISCARDED", "READY"]
    with sessions() as session:
        saved = session.scalar(select(Run).order_by(Run.id.desc()).limit(1))
        assert (saved.kind, saved.revise_text) == ("REVISE", "3월 5일로 나눠 줘 ***")

    # 이전 요청안은 이미 버려졌지만 같은 요청의 재시도는 첫 결과를 받는다
    again, _ = revise(on, text=text, key=key, draft_id=base)
    assert again.json() == {"runId": started.json()["runId"], "status": "SUCCEEDED"}
    other, _ = revise(on, text="다른 부탁", key=key, draft_id=base)
    assert error(other) == (422, "IDEMPOTENCY_KEY_REUSED")
    late, _ = revise(on, draft_id=base)
    assert error(late) == (409, "INVALID_STATE")
    assert late.json()["details"] == {"status": "DISCARDED"}


def test_revise_saves_a_later_last_day(on, sessions):
    late = calls(POSTPONE_LATE)
    revise(on, late, save(late))
    assert drafts(sessions)[0][0] == "DISCARDED"
    assert drafts(sessions)[1][:3] == ("READY", True, False)
    checks = on.get(f"{BASE}/runs/latest").json()["draft"]["checks"]
    assert (checks["totalSame"], checks["lastDateSame"]) == (True, False)


def test_revise_never_changes_the_total(on, sessions):
    less = calls(schedule((2, "2027-03-05", 50000), (3, "2027-03-31", 100000)))
    tries = [save(less, {**TEXT, "message": f"부탁 {n}"}) for n in range(3)]
    revise(on, less, *tries)
    run_view = on.get(f"{BASE}/runs/latest").json()["run"]
    assert (run_view["status"], run_view["errorCode"]) == ("FAILED", "CHECK_FAILED")
    assert [d[0] for d in drafts(sessions)] == ["READY"]  # 고치다 실패하면 이전 것이 남는다


@pytest.mark.parametrize("also_saved", [False, True])
def test_revise_declines_a_reduction(on, sessions, also_saved):
    replies = [calls(("decline_request", {}))]
    if also_saved:  # 모델이 저장과 거절을 한 번에 불러도 거절이 먼저다
        simulated, both = finish()
        both.tool_calls += replies[0].tool_calls
        replies = [simulated, both]
    _, base = revise(on, *replies, text="총액을 줄여 줘")
    view = on.get(f"{BASE}/runs/latest").json()
    assert (view["run"]["status"], view["run"]["errorCode"]) == ("SUCCEEDED", None)
    assert view["run"]["warnings"] == [{"code": "REVISE_DECLINED"}]
    assert (view["draft"]["draftId"], view["draft"]["status"]) == (base, "READY")
    with sessions() as session:
        assert session.scalar(select(func.count(OutboxEvent.id))) == 1  # 첫 요청안 것만


@pytest.mark.parametrize("declined", [False, True])
def test_warnings_stay_with_the_draft_that_is_left(on, sessions, declined):
    run(on)
    with sessions.begin() as session:
        session.scalar(select(Run)).warnings = [{"code": "INCOME_UNKNOWN"}]
    draft_id = on.get(f"{BASE}/runs/latest").json()["draft"]["draftId"]
    # 답이 없으면 모델 호출이 실패한다
    revise(on, *([calls(("decline_request", {}))] if declined else []), draft_id=draft_id)

    view = on.get(f"{BASE}/runs/latest").json()
    assert view["run"]["status"] == ("SUCCEEDED" if declined else "FAILED")
    assert (view["draft"]["draftId"], view["draft"]["status"]) == (draft_id, "READY")
    assert [w["code"] for w in view["run"]["warnings"]] == [
        "INCOME_UNKNOWN",
        *(["REVISE_DECLINED"] if declined else []),
    ]


def test_draft_sent_while_saving_stops_the_run(on, sessions):
    run(on)
    waiting = text("SELECT count(*) FROM pg_locks WHERE NOT granted")
    with sessions() as sending, sessions() as watching:
        draft = sending.scalar(select(Draft))
        draft.status, draft.sent_at = "SENT", datetime.now(UTC)
        sending.flush()  # 보낸 소식을 적는 중이고 아직 커밋하지 않았다
        again = Thread(target=run, args=(on,))
        again.start()
        until = time.monotonic() + 10
        while again.is_alive() and not watching.scalar(waiting) and time.monotonic() < until:
            time.sleep(0.05)
        sending.commit()
        again.join()
    view = on.get(f"{BASE}/runs/latest").json()
    assert (view["run"]["status"], view["run"]["errorCode"]) == ("FAILED", "STOPPED_BY_USER")
    assert [d[0] for d in drafts(sessions)] == ["SENT"]


def test_draft_is_locked_before_the_run(on, sessions):
    """다시 짜기 버튼과 실행 마무리가 같은 순서로 잠가야 서로 기다리다 멈추지 않는다."""
    engine, locked = sessions.kw["bind"], [[]]

    def committed(conn):
        locked.append([])

    def executed(conn, cursor, statement, *_):
        if "FOR UPDATE" in statement:
            locked[-1].append(statement.split("FROM ")[1].split()[0])

    event.listen(engine, "commit", committed)
    event.listen(engine, "before_cursor_execute", executed)
    try:
        revise(on, *finish())
    finally:
        event.remove(engine, "commit", committed)
        event.remove(engine, "before_cursor_execute", executed)
    draft, run = Draft.__tablename__, Run.__tablename__
    both = [tables for tables in locked if {draft, run} <= set(tables)]
    assert both and all(tables.index(draft) < tables.index(run) for tables in both)


def test_revise_refuses(on, backend, sessions):
    _, base = revise(on, *finish(), text="가" * 201)
    refused, _ = revise(on, text="가" * 201, draft_id=base)
    assert error(refused) == (400, "VALIDATION_FAILED")
    assert error(revise(on, draft_id=uuid4())[0]) == (404, "DRAFT_NOT_FOUND")
    start(sessions)
    assert error(revise(on, draft_id=base)[0]) == (409, "RUN_IN_PROGRESS")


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
    assert short_contracts({"balance": 120, "monthlyIn": {"2027-01": 0}}, dues, today) == {
        1: {"date": "2027-02-28", "needed": 30, "balance": 0, "lacking": 30},
        2: {"date": "2027-02-10", "needed": 100, "balance": 70, "lacking": 30},
    }


def test_alerted_due_next_month_is_marked_too():
    dues = [("2027-01-30", 1, 200), ("2027-02-04", 2, 300), ("2027-02-20", 3, 10)]
    today = date(2027, 1, 28)
    assert short_contracts({"balance": 100, "monthlyIn": {"2026-12": 0}}, dues, today) == {
        1: {"date": "2027-01-30", "needed": 200, "balance": 100, "lacking": 100},
        2: {"date": "2027-02-04", "needed": 300, "balance": 0, "lacking": 300},
    }


def test_same_day_dues_of_one_contract_are_added_up():
    dues = [("2027-02-28", 1, 100), ("2027-02-28", 1, 100)]
    short = short_contracts({"balance": 70, "monthlyIn": {"2027-01": 0}}, dues, date(2027, 2, 21))
    assert short == {1: {"date": "2027-02-28", "needed": 200, "balance": 70, "lacking": 130}}


def test_same_day_dues_share_the_shortfall():
    dues = [("2027-02-28", 1, 50), ("2027-02-28", 2, 30)]
    today = date(2027, 2, 21)
    assert short_contracts({"balance": 40, "monthlyIn": {"2027-01": 0}}, dues, today) == {
        1: {"date": "2027-02-28", "needed": 80, "balance": 40, "lacking": 10},
        2: {"date": "2027-02-28", "needed": 80, "balance": 40, "lacking": 30},
    }


def test_next_run_is_told_why_the_last_draft_was_rejected(on, sessions, monkeypatch):
    asked = []
    generate = FakeModel._generate

    def spy(self, messages, *args, **kwargs):
        asked.append([m.content for m in messages if m.type == "human"])
        return generate(self, messages, *args, **kwargs)

    monkeypatch.setattr(FakeModel, "_generate", spy)
    run(on)
    assert "거절" not in asked[0][0]

    draft_id = on.get(f"{BASE}/runs/latest").json()["draft"]["draftId"]
    event = ChangeAnswered(
        contractId=1,
        changeId=31,
        assistantDraftId=draft_id,
        answer="REJECTED",
        reason="3/5는 어려워요",
    )
    with sessions.begin() as session:
        record_answer(session, event)
    asked.clear()
    run(on)
    assert "3/5는 어려워요" in asked[0][0]

    # 다시 짠 안을 보내지 않고 또 부탁해도 거절 이유는 남아 있다
    asked.clear()
    run(on)
    assert "3/5는 어려워요" in asked[0][0]
