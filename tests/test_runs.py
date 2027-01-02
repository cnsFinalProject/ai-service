"""실행 기록. 시험용 PostgreSQL(TEST_DATABASE_URL)이 있어야 돈다."""

from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from openai import OpenAIError
from sqlalchemy import select

from app.agent.context import AgentContext
from app.agent.loop import first_request
from app.agent.runner import execute
from app.clients.fake import FakeBackend
from app.core.errors import AppError
from app.db.models import OutboxEvent, Run
from app.services.drafts import build_draft, change_request
from app.services.runs import fail, find_same_request, lock_running, mask, start_run
from tests.test_agent_loop import POSTPONE_LATE, TEXT, FakeModel, calls, finish, save

TODAY = date(2027, 2, 21)


def start(sessions, key=None, no_shortfall=False, contract_ids=frozenset({1})) -> int:
    with sessions.begin() as session:
        run = start_run(
            session, 7, key or uuid4(), set(contract_ids), no_shortfall, FakeBackend(), TODAY
        )
        session.flush()
        return run.id


def run_loop(sessions, run_id, replies, chosen=frozenset({1})):
    context = AgentContext(7, TODAY, FakeBackend())
    model = FakeModel(messages=iter(replies))
    step = first_request({"month": "2027-02", "amount": 30000}, set(chosen))
    execute(sessions, model, InMemorySaver(), context, run_id, set(chosen), step)


def events(session) -> list[str]:
    return [e.payload["type"] for e in session.scalars(select(OutboxEvent))]


def test_success_saves_draft_and_event_together(sessions):
    run_id = start(sessions)
    read = calls(
        ("list_my_contracts", {}),
        ("get_installments", {"contract_id": 1}),
        ("get_cashflow_summary", {}),
    )
    read.usage_metadata = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
    read.response_metadata = {"model_name": "fake"}
    run_loop(sessions, run_id, [read, *finish()])

    with sessions() as session:
        run = session.get(Run, run_id)
        assert (run.status, run.error_code, run.model_calls, run.tool_calls) == (
            "SUCCEEDED",
            None,
            3,
            5,
        )
        assert (run.input_tokens, run.output_tokens) == (100, 20)
        assert all(step["done"] for step in run.steps) and run.ended_at
        draft = run.draft
        assert (draft.status, draft.kind, draft.title) == ("READY", "SPLIT", "2/28 회차 나누기")
        assert draft.change_requests_left == 3
        [item] = draft.items
        assert (item.lender_id, item.chosen, item.reason) == (21, True, TEXT["reason"])
        assert [r["label"] for r in item.before] == ["2", "3"]
        assert item.after == [
            {"label": "2-1", "dueDate": "2027-02-28", "amount": 70000},
            {"label": "2-2", "dueDate": "2027-03-05", "amount": 30000},
            {"label": "3", "dueDate": "2027-03-31", "amount": 100000},
        ]
        [event] = session.scalars(select(OutboxEvent))
        assert (event.aggregate_id, event.topic, event.status) == (7, "signal", "PENDING")
        assert event.payload == {
            "type": "ASSISTANT_DRAFT_READY",
            "contractId": None,
            "version": None,
            "targetUserIds": [7],
            "dueDate": None,
        }


def broken_model():
    raise OpenAIError
    yield


def too_many_calls():
    while True:
        yield calls(("get_cashflow_summary", {}))


def failed_checks():
    late = calls(POSTPONE_LATE)
    return [late, *(save(late, {**TEXT, "message": f"부탁 {n}"}) for n in range(3))]


@pytest.mark.parametrize(
    ("replies", "code"),
    [
        (broken_model(), "MODEL_ERROR"),
        (too_many_calls(), "LIMIT_EXCEEDED"),
        (failed_checks(), "CHECK_FAILED"),
        ([], "INTERNAL_ERROR"),
    ],
)
def test_failure_is_recorded(sessions, replies, code):
    run_id = start(sessions)
    run_loop(sessions, run_id, replies)
    with sessions() as session:
        run = session.get(Run, run_id)
        assert (run.status, run.error_code, run.draft) == ("FAILED", code, None)
        assert events(session) == ["ASSISTANT_DRAFT_FAILED"]


def test_no_shortfall_ends_without_model(sessions):
    run_id = start(sessions, no_shortfall=True)
    with sessions() as session:
        run = session.get(Run, run_id)
        assert (run.status, run.no_shortfall, run.model_calls) == ("SUCCEEDED", True, 0)
        assert events(session) == []


def test_one_active_run_and_idempotency(sessions):
    key = uuid4()
    first = start(sessions, key)
    with sessions() as session:
        assert find_same_request(session, 7, key, {1}).id == first
        assert find_same_request(session, 7, uuid4(), {1}) is None
        with pytest.raises(AppError, match="IDEMPOTENCY_KEY_REUSED"):
            find_same_request(session, 7, key, {1, 2})
    with pytest.raises(AppError, match="REQUEST_IN_PROGRESS"):
        start(sessions, key)
    with pytest.raises(AppError, match="RUN_IN_PROGRESS"):
        start(sessions)


def test_stopped_run_is_not_overwritten(sessions):
    run_id = start(sessions)

    def stop_midway():
        yield finish()[0]
        with sessions.begin() as session:
            fail(session, lock_running(session, run_id), "STOPPED_BY_USER")
        yield from finish()

    run_loop(sessions, run_id, stop_midway())
    with sessions() as session:
        run = session.get(Run, run_id)
        assert (run.error_code, run.draft, events(session)) == ("STOPPED_BY_USER", None, [])


def test_overdue_run_times_out_and_frees_the_user(sessions):
    old = start(sessions)
    with sessions.begin() as session:
        session.get(Run, old).started_at = datetime.now(UTC) - timedelta(seconds=61)
    new = start(sessions)
    with sessions.begin() as session:
        assert session.get(Run, old).error_code == "TIMEOUT"
        session.get(Run, new).started_at = datetime.now(UTC) - timedelta(seconds=61)
    run_loop(sessions, new, finish())
    with sessions() as session:
        assert (session.get(Run, new).error_code, session.get(Run, new).draft) == ("TIMEOUT", None)


def installment(label, due, amount, paid=0):
    return {
        "label": label,
        "due": due,
        "amount": amount,
        "paidAmount": paid,
        "pendingAmount": 0,
    }


def test_draft_labels_title_and_kind():
    limits = [{"requestsInCurrent": n, "requestsMax": 3} for n in (0, 2)]
    contracts = [{"contractId": n, "lenderId": 20 + n, "limits": limits[n - 1]} for n in (1, 2)]
    text = {"reason": "이유", "message": "부탁"}
    saved = {
        "checks": {"sumSame": True, "lastDaySame": True, "payable": True},
        "items": [
            {
                "contractId": 1,
                "before": [
                    installment("1", "2027-01-31", 500, paid=500),
                    installment("2-2", "2027-03-05", 300),
                    installment("3", "2027-03-31", 1000, paid=400),
                ],
                "after": [
                    {"label": "2-2", "due": "2027-03-10", "amount": 300},
                    {"label": "3", "due": "2027-03-31", "amount": 600},
                ],
                **text,
            },
            {
                "contractId": 2,
                "before": [installment("1", "2027-04-01", 900)],
                "after": [
                    {"label": "1", "due": "2027-04-01", "amount": 400},
                    {"label": "1", "due": "2027-04-02", "amount": 500},
                ],
                **text,
            },
        ],
    }
    draft = build_draft(7, saved, contracts, chosen={1})
    assert (draft.kind, draft.title) == ("BOTH", "3/5 나누기·미루기 외 1개")
    assert draft.change_requests_left == 1
    assert [i.chosen for i in draft.items] == [True, False]
    assert [(r["label"], r["amount"]) for r in draft.items[0].before] == [("2-2", 300), ("3", 600)]
    assert [r["label"] for r in draft.items[0].after] == ["2-2", "3"]
    assert [r["label"] for r in draft.items[1].after] == ["1-1", "1-2"]


def test_split_again_keeps_the_other_labels():
    before = [
        installment("2-1", "2027-02-28", 700),
        installment("2-2", "2027-03-05", 300),
        installment("10", "2027-04-30", 1000),
    ]
    after = [
        {"label": "2-1", "due": "2027-02-28", "amount": 400},
        {"label": "2-1", "due": "2027-03-10", "amount": 300},
        {"label": "2-2", "due": "2027-03-05", "amount": 300},
        {"label": "10", "due": "2027-04-30", "amount": 1000},
    ]
    kind, rows = change_request(before, after)
    assert kind == "SPLIT"
    # 갚는 날 순서. 나눈 2-1만 이름이 바뀐다
    assert [r["label"] for r in rows] == ["2-1-1", "2-2", "2-1-2", "10"]


@pytest.mark.parametrize(
    ("written", "stored"),
    [
        ("110-1234-567890으로 줘요", "***으로 줘요"),
        ("110 123 456789로 줘요", "***로 줘요"),
        ("010 1234 5678", "***"),
        ("900101 - 1234567", "***"),
        ("1234-56-78-901234", "***"),
        ("2027-03-05 100000원", "2027-03-05 100000원"),
        ("100000원 2027-03-05", "100000원 2027-03-05"),
        ("100000 2027-03-05", "100000 2027-03-05"),
        ("010.1234.5678", "***"),
        ("(010)1234-5678", "(***"),
        ("110_123_456789", "***"),
        ("3.10 1000000", "3.10 1000000"),
        ("2027.02.10 50000", "2027.02.10 50000"),
        ("계좌 01.12 3456 7890", "계좌 ***"),
        ("01.12 3456-7890으로 줘요", "***으로 줘요"),
        ("3.10 100000 12.10 100000", "3.10 100000 12.10 100000"),
        ("3/10 1000000", "3/10 1000000"),
        ("1) 100000 2) 100000", "1) 100000 2) 100000"),
    ],
)
def test_mask_hides_long_numbers_but_keeps_dates(written, stored):
    assert mask(written) == stored
