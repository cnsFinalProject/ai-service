"""등록자 · 수정자 칸. infra DDL 주석: 요청한 회원을 적고, 사람이 시키지 않은 일만 SVC로 적는다."""

from uuid import uuid4

from sqlalchemy import select

from app.api.assistant import get_embedder
from app.db.models import Base
from app.events import relay
from app.main import app
from app.services.events import is_new
from app.services.settings import turn_on
from tests.test_agent_loop import calls, finish
from tests.test_answer import answer, ask, latest
from tests.test_ask import ASK_INCOME, replies
from tests.test_events import check
from tests.test_memories import save
from tests.test_rejections import SEARCH, FakeEmbedder, rejection
from tests.test_run_api import BASE, READ, backend, client  # noqa: F401 - 픽스처

ME, SERVICE = "MBR:7", "SVC:ai-service"


def authors(sessions) -> dict[str, set]:
    """표마다 (등록자, 수정자)."""
    with sessions() as session:
        return {
            m.class_.__name__: set(
                session.execute(select(m.class_.created_by, m.class_.updated_by)).tuples()
            )
            for m in Base.registry.mappers
        }


def test_rows_name_the_member_who_asked(client, backend, sessions, monkeypatch):  # noqa: F811
    # 회원 요청 밖에서 만든 줄. 뒤에 회원이 고치면 수정자만 바뀐다
    with sessions.begin() as session:
        turn_on(session, 7, "v1")
        is_new(session, uuid4())
    save(sessions, value="2/10")
    check(sessions)

    client.put(f"{BASE}/settings", json={"enabled": True, "consentVersion": "v1"})
    backend.contracts[7][0]["rejections"] = [rejection(1, "늦게 주면 안 돼요")]
    app.dependency_overrides[get_embedder] = FakeEmbedder
    run_id, question_id = ask(client, READ, calls(SEARCH), ASK_INCOME)
    replies(*finish())
    answer(client, run_id, question_id, remember=True)
    assert latest(client)["run"]["status"] == "SUCCEEDED"

    by_member = ("Run", "RunContract", "Question", "Rejection", "Draft", "DraftItem")
    expected = {name: {(ME, ME)} for name in by_member}
    expected |= {name: {(SERVICE, ME)} for name in ("Setting", "Memory")}
    expected |= {name: {(SERVICE, SERVICE)} for name in ("ProcessedEvent", "ShortfallCheck")}
    after = authors(sessions)
    outbox = after.pop("OutboxEvent")
    assert after == expected
    assert outbox == {(SERVICE, SERVICE), (ME, ME)}

    monkeypatch.setattr(relay, "send", lambda *_: None)
    relay.publish_pending(sessions, None)
    assert authors(sessions)["OutboxEvent"] == {(SERVICE, SERVICE), (ME, SERVICE)}
