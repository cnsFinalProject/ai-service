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
    """contract → ai, 도우미가 만든 변경 요청의 소식 (EVT-07).

    보냄 SENT · 취소 WITHDRAWN · 반영 완료 APPLIED는 약속마다 하나씩 온다.
    거절 REJECTED · 만료 EXPIRED는 묶음을 끝나게 한 약속 것만 온다.
    """

    contractId: int
    changeId: int
    assistantDraftId: UUID
    answer: Literal["SENT", "WITHDRAWN", "APPLIED", "REJECTED", "EXPIRED"]
    reasonCode: Literal["MORE_INSTALLMENTS", "DATE", "AMOUNT", "OTHER"] | None = None
    reason: str | None = None


class UserWithdrawn(BaseModel):
    """user → ai, 탈퇴함 (EVT-13)."""

    userId: int
