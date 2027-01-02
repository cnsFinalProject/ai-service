"""Kafka 스레드 두 개: 이벤트 받기와 outbox 보내기. Kafka가 죽어도 API는 계속 돈다."""

import logging
import time
from collections.abc import Callable
from datetime import date
from threading import Event, Thread
from uuid import UUID

from confluent_kafka import Consumer, KafkaException, Message, TopicPartition
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.clients.fake import FakeBackend
from app.events.relay import new_producer, publish_pending, send
from app.schemas.events import ChangeAnswered, RepaymentCheck, UserWithdrawn
from app.services.events import check_repayment, is_new, record_answer
from app.services.settings import forget_user

log = logging.getLogger(__name__)

CHECK, CHECK_RETRY = "repayment-check", "repayment-check-retry"
ANSWERED, WITHDRAWN = "change-answered", "user-withdrawn"
SCHEMAS = {ANSWERED: ChangeAnswered, WITHDRAWN: UserWithdrawn}
RETRIES = 3  # 1초 간격, common의 받는 쪽과 같다


class EventWorker:
    def __init__(
        self,
        servers: str,
        sessions: sessionmaker[Session],
        get_backend: Callable[[], FakeBackend],
        get_today: Callable[[], date],
        retry_seconds: float = 600,
    ):
        self.servers = servers
        self.sessions = sessions
        self.get_backend = get_backend
        self.get_today = get_today
        self.retry_seconds = retry_seconds
        self.producer = new_producer(servers)
        self.waiting: dict[tuple[str, int], float] = {}  # 멈춰 둔 파티션 → 다시 읽을 시각
        self.stopping = Event()
        self.threads = [Thread(target=self._consume), Thread(target=self._relay)]

    def start(self) -> None:
        for thread in self.threads:
            thread.start()

    def stop(self) -> None:
        self.stopping.set()
        for thread in self.threads:
            thread.join()

    def _relay(self) -> None:
        while not self.stopping.wait(1):
            try:
                publish_pending(self.sessions, self.producer)
            except Exception as error:  # noqa: BLE001 - 무슨 실패든 다음 번에 다시 보낸다
                log.error("outbox 보내기 실패: %s", type(error).__name__)

    def _consume(self) -> None:
        consumer = Consumer(
            {
                "bootstrap.servers": self.servers,
                "group.id": "ai-service",
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
                "allow.auto.create.topics": True,
            }
        )
        consumer.subscribe([CHECK, CHECK_RETRY, *SCHEMAS], on_revoke=self._forget_waiting)
        while not self.stopping.is_set():
            self._resume_due(consumer)
            message = consumer.poll(0.5)
            if message is None:
                continue
            if message.error():
                log.error("Kafka 받기 실패: %s", message.error().name())
                continue
            try:
                self._receive(consumer, message)
            except Exception as error:  # noqa: BLE001 - 처리도 옮겨 보내기도 못 했으니 다시 읽는다
                log.error("%s 다시 읽음: %s", _where(message), type(error).__name__)
                try:
                    consumer.seek(_position(message))
                except KafkaException as lost:  # 파티션을 잃었으면 새로 맡은 쪽이 읽는다
                    log.error("%s 되돌리지 못함: %s", _where(message), type(lost).__name__)
                self.stopping.wait(1)
        consumer.close()

    def _receive(self, consumer: Consumer, message: Message) -> None:
        topic = message.topic()
        if topic == CHECK_RETRY:
            due = message.timestamp()[1] / 1000 + self.retry_seconds
            if time.time() < due:
                # 기다리는 동안 이 파티션만 멈춘다. 다른 토픽은 계속 받는다
                consumer.pause([_position(message)])
                consumer.seek(_position(message))
                self.waiting[topic, message.partition()] = due
                return
        failed_to = self._handle(message)
        if self.stopping.is_set() and failed_to:
            return  # 끄는 중에 끊긴 재시도다. 커밋하지 않아 다음에 다시 받는다
        if failed_to:
            send(self.producer, failed_to, message.key(), message.value(), message.headers() or [])
        consumer.commit(message, asynchronous=False)

    def _handle(self, message: Message) -> str | None:
        """처리한다. 실패하면 옮겨 보낼 토픽을 돌려준다."""
        topic = message.topic()
        dead = f"{CHECK if topic == CHECK_RETRY else topic}.DLT"
        try:
            event_id = UUID(dict(message.headers() or [])["eventId"].decode())
            schema = SCHEMAS.get(topic, RepaymentCheck)
            event = schema.model_validate_json(message.value() or b"")
        except (KeyError, ValueError, AttributeError) as error:
            log.error("%s 형식 오류 → %s: %s", _where(message), dead, type(error).__name__)
            return dead  # 다시 해도 같은 결과라 재시도하지 않는다
        for attempt in range(1 + (RETRIES if topic in SCHEMAS else 0)):
            if attempt and self.stopping.wait(1):
                break
            try:
                self._process(event_id, event)
                return None
            except OperationalError:
                raise  # DB가 끊긴 것은 메시지 탓이 아니다. 버리지 않고 돌아올 때까지 다시 읽는다
            except Exception as error:  # noqa: BLE001 - 어떤 실패든 재시도 · DLT로 간다
                # 오류 글에는 거절 이유 같은 본문이 섞일 수 있어 종류만 남긴다
                log.error("%s 처리 실패: %s", _where(message), type(error).__name__)
        return CHECK_RETRY if topic == CHECK else dead

    def _process(
        self, event_id: UUID, event: RepaymentCheck | ChangeAnswered | UserWithdrawn
    ) -> None:
        with self.sessions.begin() as session:
            if not is_new(session, event_id):
                return
            if isinstance(event, ChangeAnswered):
                record_answer(session, event)
            elif isinstance(event, UserWithdrawn):
                forget_user(session, event.userId)
            else:
                check_repayment(session, event, self.get_backend(), self.get_today())

    def _resume_due(self, consumer: Consumer) -> None:
        for (topic, partition), due in list(self.waiting.items()):
            if time.time() >= due:
                consumer.resume([TopicPartition(topic, partition)])
                del self.waiting[topic, partition]

    def _forget_waiting(self, _consumer: Consumer, partitions: list[TopicPartition]) -> None:
        for p in partitions:
            self.waiting.pop((p.topic, p.partition), None)


def _position(message: Message) -> TopicPartition:
    return TopicPartition(message.topic(), message.partition(), message.offset())


def _where(message: Message) -> str:
    return f"{message.topic()}[{message.partition()}]@{message.offset()}"
