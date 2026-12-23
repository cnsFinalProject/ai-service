"""일정을 계산해 서버에 저장하고 planId만 돌려주는 도구."""

import json
from datetime import date

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.context import AgentContext
from app.agent.state import AssistantState
from app.agent.tools.read import borrowed_contract
from app.clients import BackendError
from app.services.cashflow import find_shortfall
from app.services.schedule import run_checks, schedule_errors


class ScheduleRow(BaseModel):
    no: int = Field(description="get_installments의 회차 번호. 나누면 같은 번호를 여러 줄 적는다")
    due: date
    amount: int = Field(description="원")


class ContractSchedule(BaseModel):
    contract_id: int
    rows: list[ScheduleRow] = Field(
        min_length=1, description="안 끝난 회차 전부. 바꾸지 않는 회차도 그대로 적는다"
    )


@tool
def simulate_schedule(
    schedules: list[ContractSchedule], runtime: ToolRuntime[AgentContext, AssistantState]
) -> Command | dict:
    """이 일정대로면 언제 얼마가 모자라는지 계산하고 planId를 돌려준다. 바꿀 약속만 넣는다."""
    ctx = runtime.context
    before, after, reasons = {}, {}, []
    for schedule in schedules:
        cid = schedule.contract_id
        if borrowed_contract(ctx, cid)["pendingChange"]:
            raise BackendError("CHANGE_PENDING")
        before[cid] = ctx.backend.remaining_installments(cid)
        if any(i["pendingAmount"] > 0 for i in before[cid]):
            raise BackendError("REPAYMENT_IN_PROGRESS")
        if cid in after:
            reasons.append(f"약속 {cid}: 두 번 들어 있다")
        after[cid] = [row.model_dump(mode="json") for row in schedule.rows]
        errors = schedule_errors(before[cid], after[cid], ctx.today)
        reasons += [f"약속 {cid}: {error}" for error in errors]
    if not after:
        reasons.append("바꿀 약속이 없다")
    if reasons:
        return {"ok": False, "code": "INVALID_SCHEDULE", "retryable": False, "reasons": reasons}

    shortfall = find_shortfall(ctx.backend, ctx.user_id, ctx.today, after)
    checks = run_checks(before, after, shortfall)
    plan_id = f"plan-{runtime.tool_call_id}"
    plan = {
        # 저장할 때 숫자 키가 문자열로 바뀌지 않도록 목록으로 둔다
        "schedules": [
            {"contractId": cid, "before": before[cid], "after": after[cid]} for cid in after
        ],
        "checks": checks,
        "shortfall": shortfall,
    }
    result = {"planId": plan_id, "checks": checks, "shortfall": shortfall}
    return Command(
        update={
            "plans": {plan_id: plan},
            "messages": [ToolMessage(json.dumps(result), tool_call_id=runtime.tool_call_id)],
        }
    )
