"""들어줄 수 없는 부탁이라고 끝내는 도구. 다시 부탁한 실행에서만 쓴다."""

import json

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

from app.agent.context import AgentContext
from app.agent.state import AssistantState


@tool
def decline_request(runtime: ToolRuntime[AgentContext, AssistantState]) -> Command:
    """갚을 금액을 줄이거나 회차를 빼 달라는 부탁일 때 부른다. 요청안을 만들지 않고 일이 끝난다."""
    done = ToolMessage(json.dumps({"ok": True}), tool_call_id=runtime.tool_call_id)
    return Command(update={"declined": True, "messages": [done]})
