import json
from datetime import date

import pytest
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.messages import AIMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from app.agent.context import AgentContext
from app.agent.loop import build_agent
from app.agent.tools.read import get_cashflow_summary, get_installments, list_my_contracts
from app.clients import BackendError
from app.clients.fake import FakeBackend

DRAFT = {
    "plan_id": "plan-1",
    "items": [{"contract_id": 1, "reason": "2월에 들어올 돈이 모자라요", "message": "부탁드려요"}],
}


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def calls(*tool_calls: tuple[str, dict]) -> AIMessage:
    """LLM이 한 번에 낸 도구 호출들."""
    message = AIMessage("")
    message.tool_calls = [
        {"name": name, "args": args, "id": f"{id(message)}-{i}", "type": "tool_call"}
        for i, (name, args) in enumerate(tool_calls)
    ]
    return message


def run(*replies: AIMessage, backend: FakeBackend | None = None, user_id: int = 7):
    context = AgentContext(user_id, date(2027, 2, 21), backend or FakeBackend())
    result = build_agent(FakeModel(messages=iter(replies))).invoke(
        {"messages": [("user", "요청안 만들어 줘요")]}, context=context
    )
    results = [json.loads(m.content) for m in result["messages"][:-1] if type(m) is ToolMessage]
    return result, results


def test_loop_reads_then_proposes():
    result, results = run(
        calls(("list_my_contracts", {})),
        calls(("get_installments", {"contract_id": 1}), ("get_cashflow_summary", {})),
        calls(("DraftProposal", DRAFT)),
    )

    assert results[0] == [{"contractId": 1, "pendingChange": None, "limits": {}}]
    assert results[1]["remainingAmount"] == 200000
    # 이번 달 · 나간 돈 · 앱 안에서 받은 돈은 빠지고, 다음 쪽 거래까지 더해진다
    assert results[2] == {
        "balance": 70000,
        "monthlyIn": {"2026-11": 200000, "2026-12": 210000, "2027-01": 190000},
    }
    assert result["structured_response"].plan_id == "plan-1"


def test_model_cannot_see_or_set_user_id():
    for tool in (list_my_contracts, get_installments, get_cashflow_summary):
        assert set(tool.tool_call_schema.model_json_schema().get("properties", {})) <= {
            "contract_id"
        }


def test_other_users_contract_is_refused():
    _, results = run(
        calls(("get_installments", {"contract_id": 2})), calls(("DraftProposal", DRAFT))
    )
    assert results == [{"ok": False, "code": "CONTRACT_NOT_FOUND", "retryable": False}]


def test_backend_failure_goes_back_to_model():
    class DownBackend(FakeBackend):
        def repayment_outlook(self, user_id):
            raise BackendError("UPSTREAM_UNAVAILABLE", retryable=True)

    result, results = run(
        calls(("get_cashflow_summary", {})), calls(("DraftProposal", DRAFT)), backend=DownBackend()
    )
    assert results == [{"ok": False, "code": "UPSTREAM_UNAVAILABLE", "retryable": True}]
    assert result["structured_response"]


def test_same_call_twice_is_blocked():
    _, results = run(
        calls(("get_installments", {"contract_id": 1})),
        calls(("get_installments", {"contract_id": 1})),
        calls(("DraftProposal", DRAFT)),
    )
    assert results[0]["contractId"] == 1
    assert results[1]["code"] == "DUPLICATE_CALL"


def test_limits_stop_the_run():
    with pytest.raises(ModelCallLimitExceededError):
        run(*[calls(("get_installments", {"contract_id": n})) for n in range(11)])
    with pytest.raises(ToolCallLimitExceededError):
        run(calls(*[("get_installments", {"contract_id": n}) for n in range(16)]))
