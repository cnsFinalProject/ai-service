"""되묻기에 답하고 이어서 실행 (API-AI-05)."""

from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest
from langchain.messages import ToolMessage
from sqlalchemy import select

from app.clients import BackendError
from app.db.models import OutboxEvent, Question, Run
from app.services.runs import expire_runs
from tests.test_agent_loop import FakeModel, calls, finish
from tests.test_ask import ASK_INCOME, ASK_SHARE, checkpoints, replies, with_second_contract
from tests.test_run_api import (  # noqa: F401 - 픽스처
    BASE,
    READ,
    backend,
    client,
    error,
    on,
)
from tests.test_run_api import run as press


def ask(on, *messages) -> tuple[str, str]:  # noqa: F811
    """질문에서 멈춘 실행의 runId와 questionId."""
    replies(*(messages or (READ, ASK_INCOME)))
    run_id = press(on).json()["runId"]
    return run_id, latest(on)["question"]["questionId"]


def latest(on) -> dict:  # noqa: F811
    return on.get(f"{BASE}/runs/latest").json()


def answer(on, run_id, question_id, value="3/5", **more):  # noqa: F811
    body = {"questionId": question_id, "value": value, **more}
    return on.post(f"{BASE}/runs/{run_id}/answer", json=body)


def test_answer_continues_to_a_draft(on, sessions):  # noqa: F811
    run_id, question_id = ask(on)
    replies(*finish())
    response = answer(on, run_id, question_id, remember=True)
    assert (response.status_code, response.json()) == (200, {"status": "RUNNING"})

    view = latest(on)
    assert (view["run"]["status"], view["question"]) == ("SUCCEEDED", None)
    assert view["draft"]["status"] == "READY"
    assert checkpoints(sessions) == 0
    with sessions() as session:
        run, saved = session.scalar(select(Run)), session.scalar(select(Question))
        assert (saved.answer, saved.remember) == ("3/5", True)
        # 멈추기 전에 부른 것까지 이어서 센다: 모델 2 + 2번, 도구 4 + 2번
        assert (run.model_calls, run.tool_calls) == (4, 6)
        assert all(step["done"] for step in run.steps)


@pytest.mark.parametrize(("value", "saved"), [("3/5", True), ("3/31", False)])
def test_the_answer_is_used_without_remembering_it(on, value, saved):  # noqa: F811
    """방금 답한 날로 계산한다. 3/31에 들어오면 그 전에 낼 돈이 없어 요청안이 나오지 않는다."""
    run_id, question_id = ask(on)
    replies(*finish())
    answer(on, run_id, question_id, value=value)
    assert (latest(on)["draft"] is not None) is saved


@pytest.mark.parametrize("ask_first", [True, False])
def test_question_asked_with_another_tool_is_not_lost(on, ask_first):  # noqa: F811
    """둘을 한 번에 부르면 LangGraph가 내는 마지막 상태에는 질문이 없다."""
    both = [("ask_user", {"topic": "NEXT_INCOME_DATE"}), ("get_cashflow_summary", {})]
    read = calls(("list_my_contracts", {}), ("get_installments", {"contract_id": 1}))
    replies(read, calls(*(both if ask_first else both[::-1])))
    run_id = press(on).json()["runId"]
    view = latest(on)
    assert (view["run"]["status"], view["draft"]) == ("NEEDS_USER", None)

    replies(*finish())
    answer(on, run_id, view["question"]["questionId"])
    assert latest(on)["run"]["status"] == "SUCCEEDED"


def test_long_numbers_reach_neither_the_model_nor_the_db(on, sessions, monkeypatch):  # noqa: F811
    seen = []
    original = FakeModel._generate

    def spy(self, messages, *args, **kwargs):
        seen.extend(m.content for m in messages if isinstance(m, ToolMessage))
        return original(self, messages, *args, **kwargs)

    monkeypatch.setattr(FakeModel, "_generate", spy)
    run_id, question_id = ask(on)
    replies(*finish())
    answer(on, run_id, question_id, " 2027-03-05에 110-1234-567890으로 들어와요 ")
    masked = "2027-03-05에 ***으로 들어와요"
    with sessions() as session:
        assert session.scalar(select(Question)).answer == masked
    assert any(masked in content for content in seen)
    assert not any("567890" in content for content in seen)


def test_second_question_waits_again(on, backend, sessions):  # noqa: F811
    with_second_contract(backend)
    backend.balance[7] += 500000  # 약속 2의 2월 회차를 내고도 똑같이 3만원이 모자라게
    run_id, first = ask(on)
    replies(ASK_SHARE)
    answer(on, run_id, first)
    question = latest(on)["question"]
    assert question["previousAnswer"] == "3/5"
    second = question["questionId"]
    # 이미 답한 질문에는 다시 답할 수 없다
    assert error(answer(on, run_id, first)) == (409, "INVALID_STATE")

    replies(*finish())
    assert answer(on, run_id, second, "이 약속만 바꿔요").status_code == 200
    assert latest(on)["run"]["status"] == "SUCCEEDED"
    with sessions() as session:
        saved = session.scalars(select(Question).order_by(Question.seq))
        assert [q.answer for q in saved] == ["3/5", "이 약속만 바꿔요"]
        events = session.scalars(select(OutboxEvent)).all()
        asked = [e.event_id for e in events if e.payload["type"] == "ASSISTANT_QUESTION"]
        assert len(set(asked)) == 2


def test_waiting_time_is_not_counted(on, sessions):  # noqa: F811
    run_id, question_id = ask(on)
    with sessions.begin() as session:
        session.scalar(select(Run)).started_at = datetime.now(UTC) - timedelta(days=1)
    assert latest(on)["run"]["status"] == "NEEDS_USER"
    replies(*finish())
    answer(on, run_id, question_id)
    assert latest(on)["run"]["status"] == "SUCCEEDED"


def test_server_death_after_an_answer_times_out(on, sessions):  # noqa: F811
    ask(on)
    with sessions.begin() as session:
        run = session.scalar(select(Run))
        run.status = "RUNNING"
        run.questions[0].answer = "3/5"
        run.questions[0].answered_at = datetime.now(UTC) - timedelta(seconds=61)
    assert latest(on)["run"]["errorCode"] == "TIMEOUT"
    assert checkpoints(sessions) == 0


def test_refused_answers_change_nothing(on, sessions):  # noqa: F811
    run_id, question_id = ask(on)
    other = {"X-User-Id": "8"}
    body = {"questionId": question_id, "value": "3/5"}
    response = on.post(f"{BASE}/runs/{run_id}/answer", json=body, headers=other)
    assert error(response) == (404, "RUN_NOT_FOUND")
    assert error(answer(on, uuid4(), question_id)) == (404, "RUN_NOT_FOUND")
    assert error(answer(on, run_id, str(uuid4()))) == (409, "INVALID_STATE")
    for value in ("  ", "가" * 201):
        assert answer(on, run_id, question_id, value).status_code == 400
    with sessions() as session:
        assert session.scalar(select(Question)).answer is None
    assert latest(on)["run"]["status"] == "NEEDS_USER"

    on.post(f"{BASE}/runs/{run_id}/stop")
    response = answer(on, run_id, question_id)
    assert error(response) == (409, "INVALID_STATE")
    assert response.json()["details"] == {"status": "FAILED"}


def broken(backend, monkeypatch, name, *only):  # noqa: F811
    """name 조회가 계속 실패한다. only를 주면 그 인자일 때만."""
    original = getattr(backend, name)

    def read(*args):
        if only and args != only:
            return original(*args)
        raise BackendError("UPSTREAM_UNAVAILABLE", retryable=True)

    monkeypatch.setattr(backend, name, read)


def test_unread_contract_leaves_a_partial_draft(on, backend, monkeypatch):  # noqa: F811
    with_second_contract(backend)
    broken(backend, monkeypatch, "remaining_installments", 2)
    replies(READ, *finish())
    assert press(on, 1, 2).status_code == 202

    view = latest(on)
    assert view["run"]["status"] == "SUCCEEDED"
    assert view["run"]["warnings"] == [{"contractId": 2, "lenderName": "박*영"}]
    assert view["draft"]["status"] == "READY"
    assert [item["contractId"] for item in view["draft"]["items"]] == [1]


def test_unread_contract_cannot_prove_there_is_enough_money(on, backend, monkeypatch):  # noqa: F811
    with_second_contract(backend)
    backend.balance[7] = 1000000
    broken(backend, monkeypatch, "remaining_installments", 2)
    assert error(press(on, 1)) == (503, "UPSTREAM_UNAVAILABLE")
    assert latest(on)["run"] is None


def test_unread_money_is_not_shown_as_fine(on, backend, monkeypatch):  # noqa: F811
    def unknown() -> list[bool]:
        return [c["shortfallUnknown"] for c in latest(on)["contracts"]]

    with_second_contract(backend)
    backend.balance[7] = 1000000
    assert unknown() == [False, False]
    assert latest(on)["balance"] == 1000000
    with monkeypatch.context() as down:
        broken(backend, down, "repayment_outlook")
        assert unknown() == [True, True]
        assert latest(on)["balance"] is None
    broken(backend, monkeypatch, "remaining_installments", 2)
    assert unknown() == [True, True]


def test_unread_income_is_asked_and_the_run_goes_on(on, backend, monkeypatch):  # noqa: F811
    with monkeypatch.context() as down:
        broken(backend, down, "repayment_outlook")
        broken(backend, down, "transactions_page")
        run_id, question_id = ask(on)
        question = latest(on)["question"]
        assert (question["chips"], question["recentIncome"]) == (["잘 모르겠어요"], [])

    replies(*finish())
    assert answer(on, run_id, question_id).status_code == 200
    view = latest(on)
    assert (view["run"]["status"], view["run"]["warnings"]) == ("SUCCEEDED", [])


def test_unknown_income_is_saved_with_a_warning(on, backend, monkeypatch):  # noqa: F811
    broken(backend, monkeypatch, "transactions_page")
    monkeypatch.setattr(backend, "repayment_outlook", lambda user_id: {"balance": 0})
    run_id, question_id = ask(on)
    replies(*finish())
    assert answer(on, run_id, question_id).status_code == 200

    view = latest(on)
    assert (view["run"]["status"], view["draft"]["status"]) == ("SUCCEEDED", "READY")
    assert view["run"]["warnings"] == [{"code": "INCOME_UNKNOWN"}]


def test_failed_simulation_ends_the_run_without_a_draft(on, backend, monkeypatch):  # noqa: F811
    broken(backend, monkeypatch, "repayment_outlook")
    replies(READ, *finish())
    press(on)

    view = latest(on)
    assert (view["run"]["status"], view["run"]["errorCode"]) == ("FAILED", "UPSTREAM_UNAVAILABLE")
    assert view["draft"] is None


def asked_before(sessions, **ago):
    with sessions.begin() as session:
        question = session.scalars(select(Run)).one().questions[-1]
        question.asked_at = datetime.now(UTC) - timedelta(**ago)


def test_question_without_an_answer_for_a_day_is_closed(on, sessions):  # noqa: F811
    run_id, question_id = ask(on)
    asked_before(sessions, hours=23)
    assert latest(on)["run"]["status"] == "NEEDS_USER"

    asked_before(sessions, hours=24)
    late = answer(on, run_id, question_id)
    assert error(late) == (409, "INVALID_STATE")
    assert late.json()["details"]["status"] == "FAILED"

    view = latest(on)
    assert (view["run"]["status"], view["run"]["errorCode"]) == ("FAILED", "TIMEOUT")
    assert checkpoints(sessions) == 0
    with sessions() as session:
        sent = [e.payload["type"] for e in session.scalars(select(OutboxEvent))]
    assert "ASSISTANT_DRAFT_FAILED" not in sent

    replies(*finish())
    assert press(on).status_code == 202


def set_clock(monkeypatch, sessions, asked: datetime, now: datetime):
    """asked에 물었고 지금은 now다."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr("app.services.runs.datetime", Clock)
    with sessions.begin() as session:
        session.scalars(select(Run)).one().questions[-1].asked_at = asked


def test_question_is_closed_once_the_due_date_passes(on, sessions, backend, monkeypatch):  # noqa: F811
    ask(on)
    # 한국 시간으로 갚는 날(2/28) 밤 11시에 묻고 두 시간 뒤
    asked = datetime(2027, 2, 28, 14, tzinfo=UTC)
    set_clock(monkeypatch, sessions, asked, asked + timedelta(hours=2))
    for today, status in ((date(2027, 2, 28), "NEEDS_USER"), (date(2027, 3, 1), "FAILED")):
        with sessions.begin() as session:
            expire_runs(session, 7, backend, today)
            assert session.scalars(select(Run)).one().status == status


def test_question_stays_open_when_due_dates_are_refused(on, sessions, backend, monkeypatch):  # noqa: F811
    ask(on)

    def refused(user_id):
        raise BackendError("FORBIDDEN")

    asked = datetime(2027, 2, 28, 14, tzinfo=UTC)
    set_clock(monkeypatch, sessions, asked, asked + timedelta(hours=2))
    monkeypatch.setattr(backend, "borrowed_contracts", refused)
    with sessions.begin() as session:
        expire_runs(session, 7, backend, date(2027, 3, 1))
        assert session.scalars(select(Run)).one().status == "NEEDS_USER"
