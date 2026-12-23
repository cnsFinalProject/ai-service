import pytest
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from app.schemas.draft import DraftProposal

ITEM = {"contract_id": 1, "reason": "월급이 3/5에 들어와요", "message": "나눠 갚아도 될까요?"}
GOOD = {"plan_id": "plan-1", "items": [ITEM]}


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def answer(call_id: str, args: dict) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": "DraftProposal", "args": args, "id": call_id}])


@pytest.mark.parametrize(
    "bad",
    [
        {**GOOD, "items": [{**ITEM, "amount": 70000}]},  # LLM이 금액을 적음
        {**GOOD, "items": [ITEM, ITEM]},  # 같은 약속 두 번
        {**GOOD, "items": [{**ITEM, "reason": "  "}]},
        {**GOOD, "items": [{**ITEM, "message": "가" * 101}]},
        {**GOOD, "items": []},
    ],
)
def test_rejects_bad_draft(bad):
    with pytest.raises(ValidationError):
        DraftProposal.model_validate(bad)


def test_agent_retries_until_draft_is_valid():
    with_amount = {**GOOD, "items": [{**ITEM, "amount": 70000}]}
    model = FakeModel(messages=iter([answer("1", with_amount), answer("2", GOOD)]))
    agent = create_agent(model, response_format=ToolStrategy(DraftProposal))

    result = agent.invoke({"messages": [("user", "요청안 만들어 줘요")]})

    assert result["structured_response"] == DraftProposal.model_validate(GOOD)
    assert "amount" in result["messages"][2].content  # 틀린 이유가 LLM에게 돌아간다
