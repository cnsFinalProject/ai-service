"""「이 답 기억하기」로 남긴 답(tb_asst_mmry_m). 커밋은 부르는 쪽이 한다."""

import re
from dataclasses import dataclass
from datetime import date
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.clients.fake import FakeBackend
from app.core.errors import AppError
from app.db.models import Draft, Memory, Question, Run

FULL_DAY = re.compile(r"(\d{4})\s*[-/.년]\s*(\d{1,2})\s*[-/.월]\s*(\d{1,2})")
MONTH_DAY = re.compile(r"(\d{1,2})\s*[/월]\s*(\d{1,2})")
# 「2-3일 뒤」·「1.5주 뒤」는 날짜가 아니라서, 점과 줄표는 날짜만 적었을 때만 읽는다
SHORT_DAY = re.compile(r"\s*(\d{1,2})\s*[-.]\s*(\d{1,2})\s*(?:\.|에.*)?\s*")


@dataclass(frozen=True)
class Remembered:
    value: str
    since: date

    def day(self) -> date | None:
        """답에 적힌 날. 연도가 없으면 기억한 날 뒤로 처음 오는 그 날짜로 본다."""
        # shortcut: 「2027-03-05」·「3/5」·「3.5」·「3월 5일」만 알아본다, 다른 모양이 쌓이면 답을 날짜로 받는다
        found = (
            FULL_DAY.search(self.value)
            or MONTH_DAY.search(self.value)
            or SHORT_DAY.fullmatch(self.value)
        )
        if not found:
            return None
        *years, month, day = map(int, found.groups())
        next_year = (month, day) < (self.since.month, self.since.day)
        year = years[0] if years else self.since.year + next_year
        return date(year, month, day)

    def is_past(self, today: date) -> bool:
        """날짜를 기억한 답인데 그날이 지났는지."""
        try:
            day = self.day()
            return day is not None and day < today
        except ValueError:  # 2/30처럼 없는 날짜
            return True


def load_memories(session: Session, user_id: int) -> dict[tuple[int | None, str], Remembered]:
    """실행에 넘길 기억. (빌려준 사람, 질문 종류)로 찾는다."""
    return {
        (m.lender_id, m.topic): Remembered(
            m.value, m.updated_at.astimezone(ZoneInfo("Asia/Seoul")).date()
        )
        for m in session.scalars(select(Memory).where(Memory.user_id == user_id))
    }


def told_income_date(
    memories: dict[tuple[int | None, str], Remembered], today: date
) -> date | None:
    """사용자가 알려 준 다음 입금일. 지났거나 날짜로 못 읽으면 None."""
    memory = memories.get((None, "NEXT_INCOME_DATE"))
    if memory is None or memory.is_past(today):
        return None
    day = memory.day()
    return day if day and day > today else None


def answered_income_date(session: Session, run: Run, today: date) -> date | None:
    """이 실행에서 답한 다음 입금일. 고치는 실행은 묻지 않아서 고치기 전 실행의 답을 쓴다."""
    for question in reversed(run.questions):
        if question.topic == "NEXT_INCOME_DATE" and question.answer:
            answered = question.answered_at.astimezone(ZoneInfo("Asia/Seoul")).date()
            told = Remembered(question.answer, min(answered, today))
            return told_income_date({(None, question.topic): told}, today)
    if run.base_draft_id is None:
        return None
    base = session.get_one(Draft, run.base_draft_id)
    return answered_income_date(session, session.get_one(Run, base.run_id), today)


def remember_answer(session: Session, user_id: int, question: Question) -> None:
    """같은 사람 · 같은 질문의 기억이 있으면 답만 바꾼다."""
    session.execute(
        insert(Memory)
        .values(
            user_id=user_id,
            lender_id=question.lender_id,
            topic=question.topic,
            question=question.text,
            value=question.answer,
            first_question_id=question.id,
        )
        .on_conflict_do_update(
            constraint="uk_asst_mmry_mbr_crdtr_tpc",
            set_={
                Memory.question: question.text,
                Memory.value: question.answer,
                Memory.updated_at: func.now(),
                Memory.updated_by: f"MBR:{user_id}",
            },
        )
    )


def list_memories(session: Session, user_id: int, backend: FakeBackend) -> list[dict]:
    names = {c["lenderId"]: c["lenderName"] for c in backend.borrowed_contracts(user_id)}
    mine = select(Memory).where(Memory.user_id == user_id).order_by(Memory.lender_id, Memory.topic)
    return [
        {
            "memoryId": m.memory_id,
            "lenderName": names.get(m.lender_id),
            "topic": m.topic,
            "question": m.question,
            "value": m.value,
            "updatedAt": m.updated_at,
        }
        for m in session.scalars(mine)
    ]


def get_memory(session: Session, user_id: int, memory_id: UUID) -> Memory:
    memory = session.scalar(
        select(Memory).where(Memory.memory_id == memory_id, Memory.user_id == user_id)
    )
    if memory is None:
        raise AppError("MEMORY_NOT_FOUND")
    return memory
