"""실제 연결. 내부 API 명세(INT-CTR-03 · 04, INT-TR-02 ~ 04) 모양의 가짜 응답으로 본다."""

import json
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.api import assistant
from app.clients import BackendError
from app.clients.fake import TODAY, FakeBackend
from app.clients.http import HttpBackend
from app.services.drafts import change_request
from tests.test_agent_loop import SPLIT, calls, run, save, schedule


def backend(reply):
    transport = httpx.MockTransport(reply)
    return HttpBackend("http://contract", "http://trade", "test-token", transport)


def test_calls_follow_the_spec():
    seen = []

    def reply(request: httpx.Request):
        seen.append((request.method, str(request.url)))
        assert request.headers["X-Service-Token"] == "test-token"
        return httpx.Response(200, json={"items": [], "nextCursor": None, "balance": 5})

    client = backend(reply)
    assert client.borrowed_contracts(7) == []
    assert client.repayment_outlook(7)["balance"] == 5
    client.transactions_page(7, "2027-01-01", "2027-02-21")
    client.transactions_page(7, "2027-01-01", "2027-02-21", "c2")
    page = "http://trade/internal/users/7/transactions?from=2027-01-01&to=2027-02-21"
    assert seen == [
        ("GET", "http://contract/internal/users/7/borrowed-contracts"),
        ("GET", "http://trade/internal/users/7/repayment-outlook?days=7"),
        ("GET", page),
        ("GET", f"{page}&cursor=c2"),
    ]


def test_installment_label_and_pending_repayment_are_translated():
    def item(number, label):
        row = {"installmentId": number, "label": label, "dueDate": "2027-02-28"}
        return row | {"amount": 50000, "status": "SCHEDULED"}

    body = {"remaining": 100000, "items": [item(11, "2-1-1"), item(12, "3")]}
    body["pendingRepayment"] = {"installmentId": 12, "amount": 50000, "status": "CONFIRMING"}
    rows = backend(lambda request: httpx.Response(200, json=body)).remaining_installments(1)
    assert [(r["label"], r["pendingAmount"]) for r in rows] == [("2-1-1", 0), ("3", 50000)]
    assert rows[0]["due"] == "2027-02-28"

    body["pendingRepayment"] = None
    rows = backend(lambda request: httpx.Response(200, json=body)).remaining_installments(1)
    assert [r["pendingAmount"] for r in rows] == [0, 0]


@pytest.mark.parametrize(
    ("status", "body", "code", "retryable"),
    [
        (503, "", "UPSTREAM_UNAVAILABLE", True),
        (404, '{"code": "CONTRACT_NOT_FOUND"}', "CONTRACT_NOT_FOUND", False),
        (404, "<html>", "INTERNAL_ERROR", False),
        (400, "[]", "INTERNAL_ERROR", False),
    ],
)
def test_failures_become_backend_errors(status, body, code, retryable):
    client = backend(lambda request: httpx.Response(status, text=body))
    with pytest.raises(BackendError) as e:
        client.borrowed_contracts(7)
    assert (e.value.code, e.value.retryable) == (code, retryable)


def test_timeout_is_worth_retrying():
    def reply(request):
        raise httpx.ReadTimeout("늦음")

    with pytest.raises(BackendError) as e:
        backend(reply).borrowed_contracts(7)
    assert (e.value.code, e.value.retryable) == ("UPSTREAM_UNAVAILABLE", True)


def test_validate_sends_the_new_schedule():
    sent = []

    def reply(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"valid": len(sent) == 1, "errors": []})

    before = FakeBackend().remaining_installments(1)
    rows = SPLIT[1]["schedules"][0]["rows"]
    client = backend(reply)
    assert client.validate_change(1, *change_request(before, rows)) == []
    assert sent[0]["type"] == "SPLIT"
    assert [row["label"] for row in sent[0]["newSchedule"]] == ["2-1", "2-2", "3"]
    # 이유 없이 거절해도 통과로 보지 않는다
    assert client.validate_change(1, *change_request(before, rows))


def test_validate_returns_only_the_reason_sentence():
    error = {"code": "SCHEDULE_INVALID", "message": "회차 금액의 합이 남은 돈과 달라요."}
    client = backend(lambda _: httpx.Response(200, json={"valid": False, "errors": [error]}))
    assert client.validate_change(1, "SPLIT", []) == ["회차 금액의 합이 남은 돈과 달라요."]


def test_save_is_sent_back_when_contract_refuses():
    answers = [["하루 출금 한도를 넘었다"], []]

    class Refusing(FakeBackend):
        def validate_change(self, contract_id, kind, schedule):
            return answers.pop(0)

    first = calls(SPLIT)
    second = calls(
        schedule((2, "2027-02-28", 60000), (2, "2027-03-05", 40000), (3, "2027-03-31", 100000))
    )
    result, results = run(first, save(first), second, save(second), backend=Refusing())
    assert (results[1]["code"], results[1]["reasons"]) == (
        "CHECK_FAILED",
        ["약속 1: 하루 출금 한도를 넘었다"],
    )
    assert result["draft"]
    assert answers == []


@pytest.mark.parametrize("fake", [True, False])
def test_fake_data_is_used_only_when_asked(monkeypatch, fake):
    settings = SimpleNamespace(
        fake_data=fake,
        service_token="test-token",
        contract_base_url="http://contract",
        trade_base_url="http://trade",
    )
    monkeypatch.setattr(assistant, "get_settings", lambda: settings)
    client = assistant.get_backend.__wrapped__()._client
    assert type(client) is (FakeBackend if fake else HttpBackend)
    now = datetime.now(ZoneInfo("Asia/Seoul")).date()
    assert assistant.get_today() == (TODAY if fake else now)


def test_missing_service_token_never_shows_fake_promises(monkeypatch):
    settings = SimpleNamespace(fake_data=False, service_token="")
    monkeypatch.setattr(assistant, "get_settings", lambda: settings)
    with pytest.raises(RuntimeError, match="SERVICE_TOKEN"):
        assistant.get_backend.__wrapped__()
