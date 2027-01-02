"""되묻기(HITL). 루프 상태는 서비스와 같은 PostgresSaver에 둔다."""

from datetime import date

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from sqlalchemy import select, text

from app.agent.context import AgentContext
from app.agent.loop import build_agent
from app.agent.tools.ask import UNKNOWN
from app.api.assistant import get_model
from app.clients.fake import TODAY, FakeBackend
from app.db.models import OutboxEvent, Question, Run, Setting
from app.main import app
from app.services.cashflow import next_income_date
from app.services.settings import forget_user
from tests.test_agent_loop import FakeModel, calls, finish, last_result
from tests.test_run_api import BASE, READ, backend, client, on  # noqa: F401 - 픽스처
from tests.test_run_api import run as press

ASK_INCOME = calls(("ask_user", {"topic": "NEXT_INCOME_DATE"}))
ASK_SHARE = calls(("ask_user", {"topic": "SHARE_DELAY", "contract_id": 2}))


def with_second_contract(backend: FakeBackend) -> FakeBackend:  # noqa: F811
    first = backend.contracts[7][0]
    backend.contracts[7].append({**first, "contractId": 2, "lenderId": 22, "lenderName": "박*영"})
    return backend


def replies(*messages):
    model = FakeModel(messages=iter(messages))
    app.dependency_overrides[get_model] = lambda: model


def checkpoints(sessions) -> int:
    with sessions() as session:
        return session.scalar(text("SELECT count(*) FROM checkpoints"))


def test_question_stops_the_run_and_is_shown(on, sessions):  # noqa: F811
    replies(READ, ASK_INCOME)
    press(on)

    view = on.get(f"{BASE}/runs/latest").json()
    assert view["run"]["status"] == "NEEDS_USER"
    question = view["question"]
    assert question["topic"] == "NEXT_INCOME_DATE"
    assert question["text"] == "다음 돈은 언제 들어와요?"
    assert question["chips"] == ["3/5 월급", UNKNOWN]
    assert {"date": "2026-12-05", "amount": 210000} in question["recentIncome"]
    assert question["incomeNote"] == "매달 5일쯤 월급이 들어왔어요"
    assert question["previousAnswer"] is None
    with sessions() as session:
        [saved] = session.scalars(select(Question))
        assert (saved.seq, saved.topic, saved.lender_id) == (1, "NEXT_INCOME_DATE", None)
        assert question["questionId"] == str(saved.question_id)
        [event] = session.scalars(select(OutboxEvent))
        assert event.payload["type"] == "ASSISTANT_QUESTION"
        assert event.payload["targetUserIds"] == [7]
    assert checkpoints(sessions) > 0


@pytest.mark.parametrize("how", ["stop", "turn_off", "withdraw"])
def test_stopping_deletes_the_waiting_state(on, sessions, how):  # noqa: F811
    replies(READ, ASK_INCOME)
    run_id = press(on).json()["runId"]
    if how == "stop":
        assert on.post(f"{BASE}/runs/{run_id}/stop").status_code == 200
    elif how == "turn_off":
        on.put(f"{BASE}/settings", json={"enabled": False})
    else:
        with sessions.begin() as session:
            forget_user(session, 7)
    assert checkpoints(sessions) == 0
    with sessions() as session:
        assert (session.scalar(select(Setting)) is None) == (how == "withdraw")
        assert session.scalar(select(Run)).error_code == "STOPPED_BY_USER"


def test_finished_run_leaves_no_state(on, sessions):  # noqa: F811
    press(on)
    assert on.get(f"{BASE}/runs/latest").json()["run"]["status"] == "SUCCEEDED"
    assert checkpoints(sessions) == 0


def test_share_question_needs_another_promise_in_the_short_month(on, backend):  # noqa: F811
    with_second_contract(backend)
    replies(ASK_SHARE)
    press(on)
    question = on.get(f"{BASE}/runs/latest").json()["question"]
    assert question["topic"] == "SHARE_DELAY"
    assert question["text"] == "다른 약속도 같이 바꿀까요?"
    assert question["chips"] == ["같이 미뤄도 돼요", "이 약속만 바꿔요", UNKNOWN]


def test_only_real_questions_are_asked():
    def code(*args) -> str:
        return last_result(calls(("ask_user", dict(args))))["code"]

    assert code(("topic", "SHARE_DELAY")) == "CONTRACT_REQUIRED"
    assert code(("topic", "SHARE_DELAY"), ("contract_id", 1)) == "NOTHING_TO_SHARE"
    assert code(("topic", "SHARE_DELAY"), ("contract_id", 2)) == "CONTRACT_NOT_FOUND"


def test_second_question_in_one_reply_is_refused():
    both = calls(
        ("ask_user", {"topic": "NEXT_INCOME_DATE"}),
        ("ask_user", {"topic": "SHARE_DELAY", "contract_id": 2}),
    )
    agent = build_agent(FakeModel(messages=iter([both])), InMemorySaver())
    context = AgentContext(7, TODAY, with_second_contract(FakeBackend()))
    result = agent.invoke(
        {"messages": [("user", "요청안")]}, {"configurable": {"thread_id": "1"}}, context=context
    )
    assert [i.value["topic"] for i in result["__interrupt__"]] == ["NEXT_INCOME_DATE"]


def test_the_refused_question_can_be_asked_again():
    share = ("ask_user", {"topic": "SHARE_DELAY", "contract_id": 2})
    both = calls(("ask_user", {"topic": "NEXT_INCOME_DATE"}), share)
    agent = build_agent(FakeModel(messages=iter([both, calls(share)])), InMemorySaver())
    context = AgentContext(7, TODAY, with_second_contract(FakeBackend()))
    thread = {"configurable": {"thread_id": "1"}}
    agent.invoke({"messages": [("user", "요청안")]}, thread, context=context)
    result = agent.invoke(Command(resume="3/5"), thread, context=context)
    assert [i.value["topic"] for i in result["__interrupt__"]] == ["SHARE_DELAY"]


def deposits(*rows: tuple[str, int]) -> list[dict]:
    return [{"direction": "IN", "date": d, "amount": a, "isBarobaro": False} for d, a in rows]


@pytest.mark.parametrize(
    ("days", "today", "expected"),
    [
        (("2026-11-05", "2026-12-05", "2027-01-05"), date(2027, 2, 21), date(2027, 3, 5)),
        (("2026-11-25", "2026-12-25", "2027-01-25"), date(2027, 2, 21), date(2027, 2, 25)),
        (("2026-11-30", "2026-12-31", "2027-01-31"), date(2027, 2, 21), date(2027, 2, 28)),
        # 이번 달에 받을 날이 오늘이면 다음 달이다
        (("2026-11-21", "2026-12-21", "2027-01-21"), date(2027, 2, 21), date(2027, 3, 21)),
        # 주말이라 당겨 받은 달이 있어도 원래 날짜로 어림한다
        (("2026-11-25", "2026-12-25", "2027-01-23"), date(2027, 2, 21), date(2027, 2, 25)),
        (("2026-11-08", "2026-12-05", "2027-01-05"), date(2027, 2, 21), date(2027, 3, 5)),
        (("2026-11-09", "2026-12-05", "2027-01-05"), date(2027, 2, 21), None),
        (("2026-12-05", "2027-01-05"), date(2027, 2, 21), None),
        ((), date(2027, 2, 21), None),
        # 이번에 받을 돈을 이미 당겨 받았으면 그다음 달이다
        (
            ("2026-11-25", "2026-12-25", "2027-01-25", "2027-02-23"),
            date(2027, 2, 24),
            date(2027, 3, 25),
        ),
        (
            ("2026-11-01", "2026-12-01", "2027-01-01", "2027-02-01", "2027-02-26"),
            date(2027, 2, 27),
            date(2027, 4, 1),
        ),
    ],
)
def test_next_income_date_needs_a_similar_day_every_month(days, today, expected):
    assert next_income_date(deposits(*((d, 200000) for d in days)), today) == expected


@pytest.mark.parametrize(("amount", "found"), [(160000, True), (240000, True), (241000, False)])
def test_next_income_date_needs_a_similar_amount(amount, found):
    rows = deposits(("2026-11-05", amount), ("2026-12-05", 200000), ("2027-01-05", 200000))
    assert (next_income_date(rows, date(2027, 2, 21)) is not None) == found


def test_one_large_deposit_is_not_the_monthly_income():
    monthly = deposits(("2026-11-05", 200000), ("2026-12-05", 210000), ("2027-01-05", 190000))
    once = deposits(("2027-01-20", 5000000))
    assert next_income_date(monthly + once, date(2027, 2, 21)) == date(2027, 3, 5)
    assert next_income_date(once, date(2027, 2, 21)) is None


def test_share_question_is_not_asked_about_a_chosen_promise(on, backend):  # noqa: F811
    with_second_contract(backend)
    replies(READ, ASK_SHARE, *finish())
    press(on, 1, 2)
    assert on.get(f"{BASE}/runs/latest").json()["question"] is None
