"""「이 답 기억하기」 (API-AI-09~11과 다음 실행에서 쓰기)."""

from datetime import UTC, date, datetime
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.agent.tools.ask import UNKNOWN
from app.db.models import Memory, Question, ShortfallCheck
from app.schemas.events import RepaymentCheck
from app.services.events import check_repayment
from app.services.memories import Remembered
from tests.test_agent_loop import finish
from tests.test_answer import answer, ask, latest
from tests.test_ask import ASK_INCOME, ASK_SHARE, replies, with_second_contract
from tests.test_run_api import (  # noqa: F401 - 픽스처
    BASE,
    READ,
    backend,
    client,
    error,
    on,
)
from tests.test_run_api import run as press

MEMORIES = f"{BASE}/memories"


def save(sessions, user_id=7, lender_id=None, topic="NEXT_INCOME_DATE", value="3/5") -> str:
    """2027-02-01에 기억한 답. 시험의 오늘은 2027-02-21이다."""
    with sessions.begin() as session:
        memory = Memory(
            user_id=user_id,
            lender_id=lender_id,
            topic=topic,
            question="다음 돈은 언제 들어와요?",
            value=value,
            updated_at=datetime(2027, 2, 1, tzinfo=UTC),
        )
        session.add(memory)
        session.flush()
        session.refresh(memory)
        return str(memory.memory_id)


def values(sessions) -> list[str]:
    with sessions() as session:
        return list(session.scalars(select(Memory.value)))


@pytest.mark.parametrize(
    ("value", "past"),
    [
        ("3/5", False),
        ("3/5 월급", False),
        ("2/10 월급", True),
        ("2/21", False),
        ("2월 20일", True),
        ("1/5", False),  # 2/1에 기억했으면 내년 1/5이다
        ("2/30", True),
        ("2027-02-10", True),
        ("2027년 2월 10일", True),
        ("2027-03-05", False),
        ("월말쯤", False),
        ("3.10", False),
        ("2-10", True),
        ("2027.02.10", True),
    ],
)
def test_a_remembered_date_expires(value, past):
    assert Remembered(value, date(2027, 2, 1)).is_past(date(2027, 2, 21)) is past


@pytest.mark.parametrize(
    ("value", "day"),
    [
        ("3.5", date(2027, 3, 5)),
        ("3-5.", date(2027, 3, 5)),
        ("3.5에 들어와요", date(2027, 3, 5)),
        ("3/5쯤", date(2027, 3, 5)),
        ("2-3일 뒤", None),
        ("1.5주 뒤", None),
        ("3-4일 뒤에 들어와요", None),
        ("10-15 사이", None),
    ],
)
def test_a_length_of_time_is_not_read_as_a_date(value, day):
    """「2-3일 뒤」를 2월 3일로 읽으면 내년까지 들어올 돈이 없다고 계산한다."""
    assert Remembered(value, date(2027, 2, 10)).day() == day


def test_home_alert_and_run_use_the_remembered_income_date(on, backend, sessions):  # noqa: F811
    """2/25에 들어온다고 했으면 2/28에 낼 돈은 화면 · 알림 · 실행 모두 모자라지 않는다."""

    def shown() -> tuple:
        with sessions.begin() as session:
            due = RepaymentCheck(userId=7, dueDate=date(2027, 2, 28))
            check_repayment(session, due, backend, date(2027, 2, 21))
        with sessions() as session:
            checked = session.scalar(select(ShortfallCheck.result))
        return latest(on)["contracts"][0]["statusLine"], checked

    assert shown() == ("3만원 모자람", "SHORT")
    save(sessions, value="2/25")
    assert shown() == (None, "ENOUGH")
    press(on)
    assert latest(on)["run"]["noShortfall"] is True


def test_remembered_answer_is_saved_and_the_run_goes_on(on, sessions):  # noqa: F811
    run_id, question_id = ask(on)
    replies(*finish())
    answer(on, run_id, question_id, remember=True)
    assert latest(on)["run"]["status"] == "SUCCEEDED"

    [memory] = on.get(MEMORIES).json()["memories"]
    assert (memory["question"], memory["value"]) == ("다음 돈은 언제 들어와요?", "3/5")
    assert memory["lenderName"] is None
    assert memory["topic"] == "NEXT_INCOME_DATE"


@pytest.mark.parametrize(
    "body",
    [
        {"value": "3/5"},
        {"value": UNKNOWN, "remember": True},
        {"value": "다음 주", "remember": True},  # 날짜로 못 읽으면 기억해도 쓸 데가 없다
    ],
)
def test_answer_is_not_remembered(on, sessions, body):  # noqa: F811
    run_id, question_id = ask(on)
    replies(*finish())
    answer(on, run_id, question_id, **body)
    assert values(sessions) == []


def test_new_answer_replaces_the_old_memory(on, sessions):  # noqa: F811
    save(sessions, value="2/10")  # 지난 날짜라 다시 묻는다
    run_id, question_id = ask(on)
    replies(*finish())
    answer(on, run_id, question_id, remember=True)
    assert values(sessions) == ["3/5"]


def test_memory_is_used_without_asking(on, sessions):  # noqa: F811
    save(sessions)
    replies(READ, ASK_INCOME, *finish())
    press(on)
    assert latest(on)["run"]["status"] == "SUCCEEDED"
    with sessions() as session:
        assert session.scalar(select(Question)) is None


def test_memory_belongs_to_one_lender(on, backend, sessions):  # noqa: F811
    with_second_contract(backend)
    save(sessions, lender_id=21, topic="SHARE_DELAY", value="네")
    replies(READ, ASK_SHARE)  # 계약 2의 빌려준 사람은 22다
    press(on)
    assert latest(on)["run"]["status"] == "NEEDS_USER"


def test_list_change_and_delete(on, sessions):  # noqa: F811
    memory_id = save(sessions, lender_id=21, topic="SHARE_DELAY", value="네")
    assert on.get(MEMORIES).json()["memories"][0]["lenderName"] == "김*수"

    changed = on.put(f"{MEMORIES}/{memory_id}", json={"value": " 110-1234-567890으로 "})
    assert changed.status_code == 200
    assert (changed.json()["memoryId"], changed.json()["value"]) == (memory_id, "***으로")
    assert values(sessions) == ["***으로"]

    assert on.delete(f"{MEMORIES}/{memory_id}").status_code == 204
    assert values(sessions) == []


def test_other_users_memory_is_not_found(on, sessions):  # noqa: F811
    others = save(sessions, user_id=8)
    assert on.get(MEMORIES).json() == {"memories": []}
    for memory_id in (others, uuid4()):
        url = f"{MEMORIES}/{memory_id}"
        assert error(on.put(url, json={"value": "3/6"})) == (404, "MEMORY_NOT_FOUND")
        assert error(on.delete(url)) == (404, "MEMORY_NOT_FOUND")
    assert values(sessions) == ["3/5"]


def test_turning_off_deletes_only_my_memories(on, sessions):  # noqa: F811
    save(sessions)
    save(sessions, user_id=8, value="4/1")
    on.put(f"{BASE}/settings", json={"enabled": False})
    assert values(sessions) == ["4/1"]
