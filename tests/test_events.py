"""받은 이벤트 처리. PostgreSQL이 있어야 돈다."""

from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.clients.fake import TODAY, FakeBackend
from app.core.errors import AppError
from app.db.models import Draft, OutboxEvent, Run, ShortfallCheck
from app.events import relay
from app.schemas.events import ChangeAnswered, RepaymentCheck
from app.services.events import check_repayment, is_new, record_answer
from app.services.latest import read_latest
from app.services.runs import discard
from app.services.settings import turn_on
from app.services.signals import add_signal
from tests.test_agent_loop import calls, finish
from tests.test_runs import run_loop, start

DUE = date(2027, 2, 28)


def check(sessions, user_id=7, due=DUE, backend=None, days_left=7):
    with sessions.begin() as session:
        event = RepaymentCheck(userId=user_id, dueDate=due)
        check_repayment(session, event, backend or FakeBackend(), due - timedelta(days=days_left))


def saved(sessions):
    with sessions() as session:
        checks = [
            (c.result, c.needed, c.expected_balance, c.lacking)
            for c in session.scalars(select(ShortfallCheck))
        ]
        return checks, [e.payload for e in session.scalars(select(OutboxEvent))]


@pytest.fixture
def helper_on(sessions):
    with sessions.begin() as session:
        turn_on(session, 7, "v1")


@pytest.fixture
def draft_id(sessions):
    read = calls(
        ("list_my_contracts", {}),
        ("get_installments", {"contract_id": 1}),
        ("get_cashflow_summary", {}),
    )
    run_loop(sessions, start(sessions), [read, *finish()])
    with sessions() as session:
        return session.scalar(select(Draft.draft_id))


def test_event_is_new_only_once(sessions):
    event_id = uuid4()
    for expected in (True, False):
        with sessions.begin() as session:
            assert is_new(session, event_id) is expected


def test_short_day_is_checked_and_notified_once(sessions, helper_on):
    check(sessions)
    check(sessions)  # 같은 날 갚는 다른 약속의 이벤트
    checks, signals = saved(sessions)
    assert checks == [("SHORT", 100_000, 70_000, 30_000)]
    assert [(s["type"], s["dueDate"]) for s in signals] == [("ASSISTANT_SHORTFALL", "2027-02-28")]


def test_repeated_event_keeps_the_notified_time(sessions, helper_on):
    times = []
    for days_left in (7, 7, 5):
        check(sessions, days_left=days_left)
        with sessions() as session:
            times.append(session.scalar(select(ShortfallCheck.notified_at)))
    assert times[0] == times[1] < times[2]


def test_still_short_is_notified_on_each_alert_day(sessions, helper_on):
    for days_left in (8, 7, 6, 5, 4, 3, 2, 1, 0):
        check(sessions, days_left=days_left)
    checks, signals = saved(sessions)
    assert len(checks) == 1
    assert len(signals) == 4  # 7 · 5 · 3 · 1일 전


def test_later_check_replaces_the_result(sessions, helper_on):
    check(sessions)
    backend = FakeBackend()
    backend.balance[7] = 100_000
    check(sessions, backend=backend, days_left=5)
    checks, signals = saved(sessions)
    assert checks == [("ENOUGH", 100_000, 100_000, None)]
    assert len(signals) == 1


def test_enough_day_sends_nothing(sessions, helper_on):
    backend = FakeBackend()
    backend.balance[7] = 100_000
    check(sessions, backend=backend)
    assert saved(sessions) == ([("ENOUGH", 100_000, 100_000, None)], [])


def test_helper_off_reads_nothing(sessions):
    check(sessions, backend=object())  # 거래내역을 읽으려 하면 AttributeError
    assert saved(sessions) == ([("SKIPPED_OFF", None, None, None)], [])


@pytest.mark.parametrize(
    ("answer", "reason"), [("REJECTED", "이번 달은 어려워요"), ("EXPIRED", None)]
)
def test_answer_rejects_draft(sessions, helper_on, draft_id, answer, reason):
    with sessions.begin() as session:
        event = ChangeAnswered(
            contractId=1, changeId=31, assistantDraftId=draft_id, answer=answer, reason=reason
        )
        record_answer(session, event)
    with sessions() as session:
        latest = read_latest(session, 7, FakeBackend(), TODAY)
        assert latest["draft"]["status"] == "REJECTED"
        rejection = latest["lastRejection"]
        assert (rejection["contractId"], rejection["changeId"]) == (1, 31)
        assert rejection["answer"] == answer
        assert rejection["reason"] == reason


def test_new_draft_keeps_the_rejection_before_it(sessions, helper_on, draft_id):
    with sessions.begin() as session:
        event = ChangeAnswered(
            contractId=1,
            changeId=31,
            assistantDraftId=draft_id,
            answer="REJECTED",
            reason="어려워요",
        )
        record_answer(session, event)
    read = calls(
        ("list_my_contracts", {}),
        ("get_installments", {"contract_id": 1}),
        ("get_cashflow_summary", {}),
    )
    seen = []
    for _ in range(2):
        run_loop(sessions, start(sessions), [read, *finish()])
        with sessions.begin() as session:
            latest = read_latest(session, 7, FakeBackend(), TODAY)
            rejection = latest["lastRejection"]
            seen.append((latest["draft"]["status"], rejection and rejection["reason"]))
            draft = session.scalars(select(Draft).order_by(Draft.id.desc())).first()
            draft.status = "DONE"
            draft.sent_at = draft.ended_at = datetime.now(UTC)
    assert seen == [("READY", "어려워요"), ("READY", None)]  # 다시 짠 안이 끝나면 더 안 보낸다


def test_answer_to_unknown_draft_fails(sessions):
    event = ChangeAnswered(contractId=1, changeId=31, assistantDraftId=uuid4(), answer="EXPIRED")
    with sessions.begin() as session, pytest.raises(LookupError):
        record_answer(session, event)


def test_late_event_keeps_its_created_time(sessions, monkeypatch):
    night = datetime(2027, 2, 21, 14, 30, tzinfo=UTC)  # 한국 시각 밤 11시 30분
    with sessions.begin() as session:
        add_signal(session, 7, "SHORTFALL", due="2027-02-28")
        session.flush()
        session.scalars(select(OutboxEvent)).one().created_at = night

    sent = []
    monkeypatch.setattr(relay, "send", lambda *args: sent.append(args[-1]))
    relay.publish_pending(sessions, None)
    assert sent == [int(night.timestamp() * 1000)]


def test_rejection_reason_is_stored_masked(sessions, helper_on, draft_id):
    event = ChangeAnswered(
        contractId=1,
        changeId=31,
        assistantDraftId=draft_id,
        answer="REJECTED",
        reason="110-1234-567890으로 바로 줘요",
    )
    with sessions.begin() as session:
        record_answer(session, event)
    with sessions() as session:
        latest = read_latest(session, 7, FakeBackend(), TODAY)
    assert latest["lastRejection"]["reason"] == "***으로 바로 줘요"


def _tell(sessions, draft_id, answer, change_id=31, **more):
    with sessions.begin() as session:
        event = ChangeAnswered(
            contractId=1, changeId=change_id, assistantDraftId=draft_id, answer=answer, **more
        )
        record_answer(session, event)
    with sessions() as session:
        draft = session.scalars(select(Draft).where(Draft.draft_id == draft_id)).one()
        return draft.status, draft.items[0].change_id, draft.sent_at, draft.ended_at


def test_sent_then_applied_closes_the_draft(sessions, helper_on, draft_id):
    status, change_id, sent_at, ended_at = _tell(sessions, draft_id, "SENT")
    assert (status, change_id, ended_at) == ("SENT", 31, None) and sent_at
    status, _, applied_sent_at, ended_at = _tell(sessions, draft_id, "APPLIED")
    assert status == "DONE" and ended_at and applied_sent_at == sent_at
    # 늦게 온 보냄 소식이 끝난 요청안을 되살리지 않는다
    assert _tell(sessions, draft_id, "SENT")[0] == "DONE"


def test_withdrawn_draft_can_be_sent_again(sessions, helper_on, draft_id):
    _tell(sessions, draft_id, "SENT")
    assert _tell(sessions, draft_id, "WITHDRAWN") == ("READY", None, None, None)
    _tell(sessions, draft_id, "SENT", change_id=32)
    # 앞서 취소한 요청의 소식이 또 와도 다시 보낸 요청은 그대로다
    assert _tell(sessions, draft_id, "WITHDRAWN")[:2] == ("SENT", 32)


def test_rejection_with_a_reason_code_is_accepted(sessions, helper_on, draft_id):
    assert _tell(sessions, draft_id, "REJECTED", reasonCode="DATE")[0] == "REJECTED"


def _discard(sessions, draft_id):
    with sessions.begin() as session:
        discard(session.scalars(select(Draft).where(Draft.draft_id == draft_id)).one())


def test_late_sent_brings_back_a_discarded_draft(sessions, helper_on, draft_id):
    _discard(sessions, draft_id)
    status, change_id, sent_at, ended_at = _tell(sessions, draft_id, "SENT")
    assert (status, change_id, ended_at) == ("SENT", 31, None)
    assert sent_at


def test_late_sent_wins_over_the_newer_draft(sessions, helper_on, draft_id):
    _discard(sessions, draft_id)
    read = calls(
        ("list_my_contracts", {}),
        ("get_installments", {"contract_id": 1}),
        ("get_cashflow_summary", {}),
    )
    run_loop(sessions, start(sessions), [read, *finish()])
    _tell(sessions, draft_id, "SENT")
    with sessions() as session:
        assert session.scalars(select(Draft.status).order_by(Draft.id)).all() == [
            "SENT",
            "DISCARDED",
        ]
        view = read_latest(session, 7, FakeBackend(), TODAY)
    assert view["draft"]["draftId"] == draft_id


def test_sent_draft_blocks_a_new_run(sessions, helper_on, draft_id):
    _tell(sessions, draft_id, "SENT")
    with pytest.raises(AppError) as refused:
        start(sessions)
    assert (refused.value.code, refused.value.details) == ("INVALID_STATE", {"status": "SENT"})


def test_draft_sent_during_a_run_is_not_replaced(sessions, helper_on, draft_id):
    run_id = start(sessions)
    _tell(sessions, draft_id, "SENT")
    read = calls(
        ("list_my_contracts", {}),
        ("get_installments", {"contract_id": 1}),
        ("get_cashflow_summary", {}),
    )
    run_loop(sessions, run_id, [read, *finish()])
    with sessions() as session:
        run = session.get(Run, run_id)
        assert (run.status, run.error_code) == ("FAILED", "STOPPED_BY_USER")
        assert session.scalars(select(Draft.status)).all() == ["SENT"]
