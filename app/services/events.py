"""받은 이벤트 처리. LLM은 부르지 않고, 커밋은 부르는 쪽이 한다."""

from datetime import UTC, date, datetime
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.clients.fake import FakeBackend
from app.db.models import Draft, OutboxEvent, ProcessedEvent, ShortfallCheck
from app.schemas.events import ChangeAnswered, RepaymentCheck
from app.services.cashflow import check_due_date
from app.services.memories import load_memories, told_income_date
from app.services.runs import mask
from app.services.settings import get_setting
from app.services.signals import add_signal

ALERT_DAYS = (7, 5, 3, 1)  # 갚는 날까지 남은 날


def is_new(session: Session, event_id: UUID) -> bool:
    """처리 기록을 남긴다. 처리와 같은 트랜잭션이라 실패하면 기록도 함께 사라진다."""
    row = insert(ProcessedEvent).values(event_id=event_id, processed_at=datetime.now(UTC))
    added = row.on_conflict_do_nothing().returning(ProcessedEvent.event_id)
    return session.scalar(added) is not None


def check_repayment(
    session: Session, event: RepaymentCheck, backend: FakeBackend, today: date
) -> None:
    """갚는 날 7 · 5 · 3 · 1일 전에 돈이 모자라는지 계산하고, 모자라면 그날 한 번 알린다."""
    days_left = (event.dueDate - today).days
    if days_left not in ALERT_DAYS:
        return  # 늦게 도착한 이벤트로 엉뚱한 날에 알리지 않는다
    check = {
        "result": "SKIPPED_OFF",
        "needed": None,
        "expected_balance": None,
        "lacking": None,
        "notified_at": None,
    }
    due = event.dueDate.isoformat()
    if get_setting(session, event.userId)["enabled"]:  # 꺼져 있으면 거래내역을 읽지 않는다
        told = told_income_date(load_memories(session, event.userId), today)
        needed, balance = check_due_date(backend, event.userId, due, today, told)
        short = needed > 0 and needed > balance
        check |= {
            "result": "SHORT" if short else "ENOUGH",
            "needed": needed,
            "expected_balance": balance,
            "lacking": needed - balance if short else None,
        }
        if short:
            # 같은 날 갚는 약속이 여럿이라 이벤트가 또 와도 eventId가 같아 한 번만 나간다
            event_id = add_signal(
                session, event.userId, "ASSISTANT_SHORTFALL", due=due, seq=days_left
            )
            # 그래서 알린 시각도 처음 넣은 때 그대로다
            check["notified_at"] = (
                select(OutboxEvent.created_at)
                .where(OutboxEvent.event_id == event_id)
                .scalar_subquery()
            )
    session.execute(
        insert(ShortfallCheck)
        .values(user_id=event.userId, due_date=event.dueDate, **check)
        .on_conflict_do_update(
            constraint="uk_asst_lack_idnty_mbr_sn_dudt_ymd",
            set_={
                **{getattr(ShortfallCheck, name): value for name, value in check.items()},
                ShortfallCheck.updated_at: func.now(),
                ShortfallCheck.updated_by: "SVC:ai-service",
            },
        )
    )


def record_answer(session: Session, event: ChangeAnswered) -> None:
    """보낸 요청안의 소식을 적는다. 다시 짜는 것은 사용자가 버튼을 누를 때만 한다."""
    draft = session.scalar(
        select(Draft).where(Draft.draft_id == event.assistantDraftId).with_for_update()
    )
    item = (
        next((i for i in draft.items if i.contract_id == event.contractId), None) if draft else None
    )
    if item is None:
        raise LookupError("요청안에 없는 약속의 답이다")
    now = datetime.now(UTC)
    if event.answer == "WITHDRAWN":
        # 취소한 뒤 다시 보냈으면 changeId가 달라 늦게 온 옛 취소는 지나친다
        if item.change_id == event.changeId and draft.status == "SENT":
            item.change_id = None
            if all(i.change_id is None for i in draft.items):
                draft.status, draft.sent_at = "READY", None
        return
    if draft.status == "DISCARDED":
        # 보낸 소식이 오기 전에 버리거나 고친 요청안도 실제로는 보낸 것이다
        draft.status, draft.ended_at = "READY", None
        session.execute(
            update(Draft)
            .where(Draft.user_id == draft.user_id, Draft.status == "READY", Draft.id != draft.id)
            .values(status="DISCARDED", ended_at=now)
        )
    if event.answer in ("SENT", "APPLIED"):
        if draft.status in ("READY", "SENT"):
            item.change_id = event.changeId
            draft.sent_at = draft.sent_at or now
            draft.status = "SENT"
            if event.answer == "APPLIED":
                draft.status, draft.ended_at = "DONE", now
        return
    item.change_id = event.changeId
    item.answer = event.answer
    item.answer_reason = mask(event.reason) if event.answer == "REJECTED" and event.reason else None
    item.answered_at = now
    if draft.status in ("READY", "SENT"):
        draft.status = "REJECTED"
        draft.sent_at = draft.sent_at or now
