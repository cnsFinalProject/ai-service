"""다른 서비스가 보내는 Kafka 이벤트 본문. 쓰는 값만 적는다."""

from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class RepaymentCheck(BaseModel):
    """trade → ai, 갚는 날 7 · 5 · 3 · 1일 전 (EVT-10)."""

    userId: int
    dueDate: date


class ChangeAnswered(BaseModel):
    """contract → ai, 도우미가 만든 변경 요청이 거절 · 만료됨 (EVT-07)."""

    contractId: int
    changeId: int
    assistantDraftId: UUID
    answer: Literal["REJECTED", "EXPIRED"]
    reason: str | None = None


class UserWithdrawn(BaseModel):
    """user → ai, 탈퇴함 (EVT-13)."""

    userId: int
