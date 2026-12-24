"""planId의 일정을 자동 확인하고 요청안으로 남기는 도구."""

import json

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

from app.agent.context import AgentContext
from app.agent.state import AssistantState
from app.agent.tools.simulate import make_plan, refuse
from app.schemas.draft import DraftItemProposal, DraftProposal
from app.services.drafts import change_request

MAX_CHECK_FEEDBACK = 2


class DraftCheckFailed(Exception):
    """되먹임을 다 쓰고도 자동 확인을 통과하지 못했다. 실행 기록의 CHECK_FAILED가 된다."""


@tool(args_schema=DraftProposal)
def save_draft(
    plan_id: str,
    items: list[DraftItemProposal],
    runtime: ToolRuntime[AgentContext, AssistantState],
) -> Command | dict:
    """계산한 일정(planId)을 요청안으로 저장한다. 저장하면 일이 끝난다."""
    saved = runtime.state.get("plans", {}).get(plan_id)
    if saved is None:
        return refuse("PLAN_NOT_FOUND", ["simulate_schedule이 돌려준 planId가 아니다"])
    after = {s["contractId"]: s["after"] for s in saved["schedules"]}
    texts = {item.contract_id: item for item in items}
    if set(texts) != set(after):
        return refuse("PLAN_MISMATCH", [f"items에는 이 약속이 하나씩 있어야 한다: {sorted(after)}"])

    # 계산한 뒤 송금이나 날짜가 바뀌었을 수 있어, 저장 직전 값으로 다시 확인한다
    plan, reasons = make_plan(runtime.context, after)
    revising = runtime.context.revising
    if not reasons:
        # 부탁받은 안은 마지막 날 · 낼 수 있음이 안 맞아도 그대로 보여 주고 보내기만 막는다.
        # 합계가 달라지면 감액이라 부탁받아도 저장하지 않는다
        reasons = [
            f"{name}가 false다"
            for name, passed in plan["checks"].items()
            if not passed and (name == "sumSame" or not revising)
        ]
    # 마지막 날이 달라지면 contract가 거절할 것이 뻔하고, 어차피 보낼 수 없는 안이라 묻지 않는다
    if not reasons and plan["checks"]["lastDaySame"]:
        backend = runtime.context.backend
        reasons = [
            f"약속 {s['contractId']}: {error}"
            for s in plan["schedules"]
            for error in backend.validate_change(
                s["contractId"], *change_request(s["before"], s["after"])
            )
        ]
    if reasons:
        if _failed_checks(runtime.state["messages"]) >= MAX_CHECK_FEEDBACK:
            raise DraftCheckFailed(reasons)
        return refuse("CHECK_FAILED", reasons)

    draft = {
        "checks": plan["checks"],
        "warnings": plan["warnings"],
        "items": [
            {
                **schedule,
                "reason": texts[schedule["contractId"]].reason,
                "message": texts[schedule["contractId"]].message,
            }
            for schedule in plan["schedules"]
        ],
    }
    done = ToolMessage(json.dumps({"ok": True}), tool_call_id=runtime.tool_call_id)
    return Command(update={"draft": draft, "messages": [done]})


def _failed_checks(messages: list) -> int:
    # 인자 형식 오류는 JSON이 아닌 글로 돌아오므로 json.loads로 읽지 않는다
    return sum(
        isinstance(m, ToolMessage)
        and m.name == "save_draft"
        and m.content.startswith('{"ok": false, "code": "CHECK_FAILED"')
        for m in messages
    )
