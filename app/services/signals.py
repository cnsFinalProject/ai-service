"""알림 쪽지(signal)를 outbox에 넣는다. 커밋은 부르는 쪽이 한다."""

from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.db.models import OutboxEvent


def add_signal(
    session: Session,
    user_id: int,
    kind: str,
    run_id: UUID | None = None,
    due: str | None = None,
    seq: int | None = None,
) -> UUID:
    # 같은 일이면 eventId도 늘 같아서, 다시 만들어 보내도 받는 쪽이 중복을 거른다
    name = f"{kind}:{run_id}" if run_id else f"{kind}:{user_id}:{due}"
    if seq:  # 여러 번 나오는 알림의 구분값(질문 번호 · 남은 날). 없으면 둘째부터 중복으로 걸린다
        name = f"{name}:{seq}"
    event_id = uuid5(NAMESPACE_URL, name)
    # 요청안은 약속 여러 개에 걸쳐서 contractId · version이 없다
    payload = {
        "type": kind,
        "contractId": None,
        "version": None,
        "targetUserIds": [user_id],
        "dueDate": due,
    }
    session.execute(
        insert(OutboxEvent)
        .values(
            event_id=event_id,
            aggregate_id=user_id,
            topic="signal",
            payload=payload,
        )
        .on_conflict_do_nothing()
    )
    return event_id
