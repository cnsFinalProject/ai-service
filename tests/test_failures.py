"""실패와 재시도. 잠깐의 실패는 다시 부르고, 끝내 안 되면 예비 모델이나 예외로 넘긴다."""

import pytest
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelTimeoutError,
)

from app.agent.context import AgentContext
from app.agent.loop import build_agent
from app.clients import BackendError, RetryingReads
from app.clients.fake import TODAY, FakeBackend
from tests.test_agent_loop import FakeModel, finish


class FailingModel(FakeModel):
    """처음 몇 번은 errors의 예외를 내고, 그다음부터 messages로 답한다."""

    errors: list

    def _generate(self, *args, **kwargs):
        if self.errors:
            raise self.errors.pop(0)
        return super()._generate(*args, **kwargs)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)


def draft(model, fallback=None):
    context = AgentContext(7, TODAY, FakeBackend())
    messages = {"messages": [("user", "요청안")]}
    return build_agent(model, fallback=fallback).invoke(messages, context=context)["draft"]


def test_model_is_called_again_twice():
    assert draft(FailingModel(messages=iter(finish()), errors=[ModelAPIError()] * 2))
    with pytest.raises(ModelAPIError):
        draft(FailingModel(messages=iter(finish()), errors=[ModelAPIError()] * 3))


@pytest.mark.parametrize("error", [ModelAuthenticationError, ModelTimeoutError])
def test_error_not_worth_retrying_goes_straight_to_fallback(error):
    model = FailingModel(messages=iter([]), errors=[error() for _ in range(9)])
    fallback = FakeModel(messages=iter(finish()))
    assert draft(model, fallback)
    # 저장까지 모델을 두 번 부르니, 다시 부르지 않았으면 예외도 두 번만 쓴다
    assert len(model.errors) == 9 - len(finish())


def test_read_is_called_again_only_when_retryable():
    calls = []

    class Client:
        def read(self, code, retryable):
            calls.append(code)
            if len(calls) < 3:
                raise BackendError(code, retryable)
            return "값"

    assert RetryingReads(Client()).read("UPSTREAM_UNAVAILABLE", True) == "값"
    calls.clear()
    with pytest.raises(BackendError):
        RetryingReads(Client()).read("CONTRACT_NOT_FOUND", False)
    assert len(calls) == 1
