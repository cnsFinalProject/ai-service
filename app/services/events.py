"""받은 이벤트 처리. LLM은 부르지 않고, 커밋은 부르는 쪽이 한다."""

from datetime import UTC, date, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.clients.fake import FakeBackend
from app.db.models import Draft, ProcessedEvent, ShortfallCheck
from app.schemas.events import ChangeAnswered, RepaymentCheck
from app.services.cashflow import check_due_date
from app.services.settings import get_setting
from app.services.signals import add_signal


def is_new(session: Session, event_id: UUID) -> bool:
    """처리 기록을 남긴다. 처리와 같은 트랜잭션이라 실패하면 기록도 함께 사라진다."""
    row = insert(ProcessedEvent).values(event_id=event_id, processed_at=datetime.now(UTC))
    added = row.on_conflict_do_nothing().returning(ProcessedEvent.event_id)
    return session.scalar(added) is not None


def check_repayment(
    session: Session, event: RepaymentCheck, backend: FakeBackend, today: date
) -> None:
    """그날 돈이 모자라는지 계산하고, 모자라면 한 번만 알린다."""
    same_day = select(ShortfallCheck.id).where(
        ShortfallCheck.user_id == event.userId, ShortfallCheck.due_date == event.dueDate
    )
    if session.scalar(same_day):
        return  # 같은 날 갚는 다른 약속의 이벤트가 이미 모두 합쳐 계산했다
    check = {"user_id": event.userId, "due_date": event.dueDate, "result": "SKIPPED_OFF"}
    due = event.dueDate.isoformat()
    if get_setting(session, event.userId)["enabled"]:  # 꺼져 있으면 거래내역을 읽지 않는다
        needed, balance = check_due_date(backend, event.userId, due, today)
        short = needed > 0 and needed > balance
        check |= {
            "result": "SHORT" if short else "ENOUGH",
            "needed": needed,
            "expected_balance": balance,
            "lacking": needed - balance if short else None,
            "notified_at": datetime.now(UTC) if short else None,
        }
    row = insert(ShortfallCheck).values(check).on_conflict_do_nothing()
    saved = session.scalar(row.returning(ShortfallCheck.id))
    if saved and check["result"] == "SHORT":
        add_signal(session, event.userId, "ASSISTANT_SHORTFALL", due=due)


def record_answer(session: Session, event: ChangeAnswered) -> None:
    """거절 · 만료를 요청안에 적는다. 다시 짜는 것은 사용자가 버튼을 누를 때만 한다."""
    draft = session.scalar(
        select(Draft).where(Draft.draft_id == event.assistantDraftId).with_for_update()
    )
    item = (
        next((i for i in draft.items if i.contract_id == event.contractId), None) if draft else None
    )
    if item is None:
        raise LookupError("요청안에 없는 약속의 답이다")
    now = datetime.now(UTC)
    item.change_id = event.changeId
    item.answer = event.answer
    item.answer_reason = event.reason if event.answer == "REJECTED" else None
    item.answered_at = now
    if draft.status in ("READY", "SENT"):
        draft.status = "REJECTED"
        draft.sent_at = draft.sent_at or now
