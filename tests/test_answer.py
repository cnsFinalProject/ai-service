"""되묻기에 답하고 이어서 실행 (API-AI-05)."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from langchain.messages import ToolMessage
from sqlalchemy import select

from app.db.models import Question, Run
from tests.test_agent_loop import FakeModel, finish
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
    second = latest(on)["question"]["questionId"]
    # 이미 답한 질문에는 다시 답할 수 없다
    assert error(answer(on, run_id, first)) == (409, "INVALID_STATE")

    replies(*finish())
    assert answer(on, run_id, second, "이 약속만 바꿔요").status_code == 200
    assert latest(on)["run"]["status"] == "SUCCEEDED"
    with sessions() as session:
        saved = session.scalars(select(Question).order_by(Question.seq))
        assert [q.answer for q in saved] == ["3/5", "이 약속만 바꿔요"]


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
