"""진짜 브로커로 받기 · 다시 받기 · 보내기를 확인한다. TEST_KAFKA_SERVERS가 있어야 돈다."""

import json
import os
import time
from uuid import uuid4

import pytest
from confluent_kafka import Consumer
from confluent_kafka.admin import AdminClient, NewTopic
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError

from app.clients.fake import TODAY, FakeBackend
from app.db.models import OutboxEvent, ProcessedEvent, Setting, ShortfallCheck
from app.events.relay import new_producer, send
from app.events.worker import EventWorker
from app.services.events import is_new
from app.services.settings import turn_on

SERVERS = os.getenv("TEST_KAFKA_SERVERS", "")
pytestmark = pytest.mark.skipif(not SERVERS, reason="TEST_KAFKA_SERVERS 없음")
BODY = json.dumps({"userId": 7, "contractId": 1, "dueDate": "2027-02-28", "amount": 100000})


class Down(FakeBackend):
    """처음 failures번은 실패한다."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    def borrowed_contracts(self, user_id):
        if self.failures:
            self.failures -= 1
            raise ConnectionError
        return super().borrowed_contracts(user_id)


def until(check, seconds=20):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if result := check():
            return result
        time.sleep(0.2)
    raise AssertionError("시간 안에 끝나지 않았다")


@pytest.fixture(scope="module", autouse=True)
def topics():
    names = ["repayment-check", "repayment-check-retry", "change-answered", "user-withdrawn"]
    names += ["signal", "repayment-check.DLT", "change-answered.DLT", "user-withdrawn.DLT"]
    admin = AdminClient({"bootstrap.servers": SERVERS})
    missing = set(names) - set(admin.list_topics(timeout=5).topics)
    for future in (
        admin.create_topics([NewTopic(n, 1, 1) for n in missing]).values() if missing else []
    ):
        future.result(10)


@pytest.fixture
def run_worker(sessions):
    workers = []
    with sessions.begin() as session:
        turn_on(session, 7, "v1")

    def run(backend):
        worker = EventWorker(SERVERS, sessions, lambda: backend, lambda: TODAY, retry_seconds=2)
        worker.start()
        workers.append(worker)

    yield run
    for worker in workers:
        worker.stop()


def publish(topic, body, event_id):
    send(new_producer(SERVERS), topic, "1", body, [("eventId", event_id.encode())])


def received(topic, event_id):
    """토픽을 처음부터 읽어 그 eventId의 메시지를 찾는다."""
    consumer = Consumer(
        {"bootstrap.servers": SERVERS, "group.id": str(uuid4()), "auto.offset.reset": "earliest"}
    )
    consumer.subscribe([topic])

    def find():
        message = consumer.poll(0.2)
        if message and not message.error():
            return message if dict(message.headers())["eventId"].decode() == event_id else None

    try:
        return until(find)
    finally:
        consumer.close()


def count(sessions, model):
    with sessions() as session:
        return session.scalar(select(func.count()).select_from(model))


def test_check_event_becomes_signal(sessions, run_worker):
    event_id = str(uuid4())
    publish("repayment-check", BODY, event_id)
    publish("repayment-check", BODY, event_id)  # 같은 이벤트가 두 번 온다
    run_worker(FakeBackend())

    def published():
        with sessions() as session:
            return session.scalar(select(OutboxEvent).where(OutboxEvent.status == "PUBLISHED"))

    event = until(published)
    signal = received("signal", str(event.event_id))
    assert signal.key() == b"7"
    assert signal.timestamp()[1] == int(event.created_at.timestamp() * 1000)
    assert json.loads(signal.value()) == event.payload
    assert count(sessions, ProcessedEvent) == count(sessions, ShortfallCheck) == 1


def test_failed_check_is_tried_again_later(sessions, run_worker):
    publish("repayment-check", BODY, str(uuid4()))
    started = time.time()
    run_worker(Down(failures=1))
    until(lambda: count(sessions, ShortfallCheck))
    assert time.time() - started > 2


def test_check_failing_twice_goes_to_dlt(sessions, run_worker):
    event_id = str(uuid4())
    publish("repayment-check", BODY, event_id)
    run_worker(Down(failures=2))
    assert received("repayment-check.DLT", event_id).value() == BODY.encode()
    assert count(sessions, ProcessedEvent) == 0


@pytest.mark.parametrize("topic", ["change-answered", "user-withdrawn"])
def test_bad_message_goes_to_dlt(sessions, run_worker, topic):
    publish(topic, "{}", bad := str(uuid4()))
    run_worker(FakeBackend())
    assert received(f"{topic}.DLT", bad)


def test_event_waits_until_db_is_back(sessions, run_worker, monkeypatch):
    calls = []

    def is_new_after_outage(session, event_id):
        calls.append(event_id)
        if len(calls) <= 5:  # 재시도 3번보다 오래 끊긴다
            raise OperationalError("select 1", {}, ConnectionError())
        return is_new(session, event_id)

    monkeypatch.setattr("app.events.worker.is_new", is_new_after_outage)
    publish("user-withdrawn", json.dumps({"userId": 7}), str(uuid4()))
    run_worker(FakeBackend())
    until(lambda: count(sessions, Setting) == 0)
    assert len(calls) == 6


def test_withdrawn_user_is_forgotten(sessions, run_worker):
    run_worker(FakeBackend())
    assert count(sessions, Setting) == 1
    publish("user-withdrawn", '{"userId": 7}', str(uuid4()))
    until(lambda: count(sessions, Setting) == 0)
