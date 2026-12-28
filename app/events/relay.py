"""outbox에 쌓인 이벤트를 Kafka로 보낸다. common의 OutboxRelay와 같은 규칙이다."""

import json
from datetime import UTC, datetime

from confluent_kafka import KafkaException, Producer
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import OutboxEvent

BATCH = 100
SEND_SECONDS = 5


class SendFailed(Exception):
    pass


def new_producer(servers: str) -> Producer:
    return Producer(
        {
            "bootstrap.servers": servers,
            "enable.idempotence": True,
            "message.timeout.ms": SEND_SECONDS * 1000,
        }
    )


def send(producer: Producer, topic: str, key, value, headers: list, timestamp: int = 0) -> None:
    """브로커가 받았다고 답할 때까지 기다린다. timestamp(ms)가 0이면 보낸 시각이 들어간다."""
    result = []
    producer.produce(
        topic,
        value,
        key,
        headers=headers,
        timestamp=timestamp,
        on_delivery=lambda error, _: result.append(error),
    )
    producer.flush(SEND_SECONDS + 1)
    if result != [None]:
        raise SendFailed(topic)


def publish_pending(sessions: sessionmaker[Session], producer: Producer) -> None:
    """넣은 순서대로 보낸다. 하나가 실패하면 멈춰서 순서를 지키고, 다음 번에 거기서부터 보낸다."""
    pending = (
        select(OutboxEvent)
        .where(OutboxEvent.status == "PENDING")
        .order_by(OutboxEvent.id)
        .limit(BATCH)
        .with_for_update()  # 서버가 여러 대여도 한 대씩 보낸다
    )
    failure = None
    with sessions.begin() as session:
        for event in session.scalars(pending).all():
            headers = [("eventId", str(event.event_id).encode())]
            value = json.dumps(event.payload, ensure_ascii=False)
            # 늦게 보내도 생긴 시각을 남긴다. 알림이 이 시각으로 밤인지 본다
            created = int(event.created_at.timestamp() * 1000)
            try:
                send(producer, event.topic, str(event.aggregate_id), value, headers, created)
            except (SendFailed, KafkaException, BufferError) as error:
                # 앞서 보낸 것은 보냄으로 남기고 나서 알린다
                failure = error
                break
            event.status = "PUBLISHED"
            event.published_at = datetime.now(UTC)
    if failure:
        raise failure
