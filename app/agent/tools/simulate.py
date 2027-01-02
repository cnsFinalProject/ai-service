"""일정을 계산해 서버에 저장하고 planId만 돌려주는 도구."""

import json
from datetime import date
from typing import Annotated

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.context import AgentContext
from app.agent.state import AssistantState
from app.agent.tools.read import borrowed_contract
from app.clients import BackendError
from app.services.cashflow import first_shortfall, read_cashflow, read_dues
from app.services.memories import told_income_date
from app.services.schedule import run_checks, schedule_errors


class ScheduleRow(BaseModel):
    label: str = Field(
        description="get_installments의 label 그대로. 나누면 같은 label을 여러 줄 적는다"
    )
    due: date
    amount: int = Field(description="원")


class ContractSchedule(BaseModel):
    contract_id: int
    rows: list[ScheduleRow] = Field(
        min_length=1, description="안 끝난 회차 전부. 바꾸지 않는 회차도 그대로 적는다"
    )


def make_plan(ctx: AgentContext, after: dict[int, list[dict]]) -> tuple[dict, list[str]]:
    """바꾼 일정의 계획과, 규칙에 어긋난 점. 저장 직전에도 최신 값으로 다시 부른다."""
    before, reasons = {}, []
    for cid, rows in after.items():
        if borrowed_contract(ctx, cid)["pendingChange"]:
            raise BackendError("CHANGE_PENDING")
        before[cid] = ctx.backend.remaining_installments(cid)
        if any(i["pendingAmount"] > 0 for i in before[cid]):
            raise BackendError("REPAYMENT_IN_PROGRESS")
        reasons += [f"약속 {cid}: {e}" for e in schedule_errors(before[cid], rows, ctx.today)]
    if reasons:
        return {}, reasons
    dues, unread = read_dues(ctx.backend, ctx.user_id, after)
    told = ctx.told_income or told_income_date(ctx.memories, ctx.today)
    cashflow = read_cashflow(
        ctx.backend,
        ctx.user_id,
        ctx.today,
        told,
        income_required=False,
        assume_late_income=True,
    )
    shortfall = first_shortfall(cashflow, dues, ctx.today)
    # 들어올 날이나 돈을 모르면 모자란다는 계산도 믿을 수 없다. 막지 않고 경고를 달아 저장한다
    income_unknown = shortfall is not None and not (
        cashflow["nextIncomeDate"] and any(cashflow["monthlyIn"].values())
    )
    return {
        # 저장할 때 숫자 키가 문자열로 바뀌지 않도록 목록으로 둔다
        "schedules": [
            {"contractId": cid, "before": before[cid], "after": after[cid]} for cid in after
        ],
        "checks": run_checks(before, after, None if income_unknown else shortfall),
        "shortfall": shortfall,
        "incomeUnknown": income_unknown,
        "warnings": [{"contractId": cid} for cid in unread]
        + ([{"code": "INCOME_UNKNOWN"}] if income_unknown else []),
    }, []


def refuse(code: str, reasons: list[str]) -> dict:
    return {"ok": False, "code": code, "retryable": False, "reasons": reasons}


@tool
def simulate_schedule(
    schedules: Annotated[list[ContractSchedule], Field(min_length=1)],
    runtime: ToolRuntime[AgentContext, AssistantState],
) -> Command | dict:
    """이 일정대로면 언제 얼마가 모자라는지 계산하고 planId를 돌려준다. 바꿀 약속만 넣는다."""
    after = {s.contract_id: [row.model_dump(mode="json") for row in s.rows] for s in schedules}
    if len(after) != len(schedules):
        return refuse("INVALID_SCHEDULE", ["같은 약속이 두 번 들어 있다"])
    plan, reasons = make_plan(runtime.context, after)
    if reasons:
        return refuse("INVALID_SCHEDULE", reasons)
    plan_id = f"plan-{runtime.tool_call_id}"
    result = {"planId": plan_id} | {k: plan[k] for k in ("checks", "shortfall", "incomeUnknown")}
    return Command(
        update={
            "plans": {plan_id: plan},
            "messages": [ToolMessage(json.dumps(result), tool_call_id=runtime.tool_call_id)],
        }
    )
