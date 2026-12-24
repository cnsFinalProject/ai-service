"""알림 쪽지(signal)를 outbox에 넣는다. 커밋은 부르는 쪽이 한다."""

from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy.orm import Session

from app.db.models import OutboxEvent


def add_signal(
    session: Session, user_id: int, kind: str, run_id: UUID | None = None, due: str | None = None
) -> None:
    # 같은 일이면 eventId도 늘 같아서, 다시 만들어 보내도 받는 쪽이 중복을 거른다
    name = f"{kind}:{run_id}" if run_id else f"{kind}:{user_id}:{due}"
    # 요청안은 약속 여러 개에 걸쳐서 contractId · version이 없다
    payload = {
        "type": kind,
        "contractId": None,
        "version": None,
        "targetUserIds": [user_id],
        "dueDate": due,
    }
    session.add(
        OutboxEvent(
            event_id=uuid5(NAMESPACE_URL, name),
            aggregate_id=user_id,
            topic="signal",
            payload=payload,
        )
    )
