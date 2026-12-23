import json
from unittest.mock import MagicMock

import langsmith
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.agent.context import AgentContext
from app.agent.loop import first_request, stream_draft
from app.clients.fake import TODAY, FakeBackend
from app.core.tracing import masking_client, start_tracing
from tests.test_agent_loop import calls, finish

NAME, ACCOUNT = "홍길동", "110-123-456789"


class ScriptedModel(BaseChatModel):
    """추적이 켜지면 GenericFakeChatModel은 답 목록이 먼저 소모된다."""

    replies: list = Field(repr=False)  # 모델 설명글도 추적에 실린다
    _llm_type = "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture
def uploaded():
    """LangSmith로 나가는 본문을 가로챈다."""
    bodies = []

    def request(method, url, data=None, **kwargs):
        bodies.append(json.dumps(json.loads(data), ensure_ascii=False))
        return MagicMock(status_code=200)

    session = MagicMock()
    session.request.side_effect = request
    client = masking_client("test", session=session, auto_batch_tracing=False)
    langsmith.configure(client=client, enabled=True, project_name="test")
    yield bodies
    langsmith.configure(client=None, enabled=None, project_name=None)


def draft_with_personal_data(*replies):
    backend = FakeBackend()
    backend.contracts[7][0] |= {"lenderName": NAME, "lenderAccount": ACCOUNT}
    backend.installments[1][0]["payAccount"] = ACCOUNT
    context = AgentContext(user_id=7, today=TODAY, backend=backend)
    step = first_request(None, {1})
    return list(stream_draft(ScriptedModel(replies=list(replies)), None, "t", context, step))[-1]


def test_names_and_accounts_do_not_reach_the_trace(uploaded):
    state = draft_with_personal_data(
        calls(("list_my_contracts", {}), ("get_installments", {"contract_id": 1})), *finish()
    )

    assert state["draft"]
    sent = "\n".join(uploaded)
    assert "get_installments" in sent and '"payAccount": "***"' in sent.replace("\\", "")
    assert NAME not in sent and ACCOUNT not in sent


def test_errors_are_masked_too(uploaded):
    with pytest.raises(ValueError, match=ACCOUNT):
        draft_with_personal_data(ValueError(f"{ACCOUNT} 오류"))

    sent = "\n".join(uploaded)
    assert "*** 오류" in sent and ACCOUNT not in sent


def test_deep_values_are_masked(uploaded):
    value = ACCOUNT
    for _ in range(30):
        value = {"in": value}
    langsmith.traceable(lambda deep: None, name="deep")(value)
    assert '"***"' in uploaded[0] and ACCOUNT not in uploaded[0]


def test_no_key_means_no_trace(uploaded, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    start_tracing("", "test")
    draft_with_personal_data(*finish())
    assert uploaded == []
