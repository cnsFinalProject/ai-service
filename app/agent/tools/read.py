"""조회 도구 3개. 실명 · 거래 한 줄씩 · 거절 이유 원문은 돌려주지 않는다."""

from langchain.tools import ToolRuntime, tool

from app.agent.context import AgentContext
from app.clients import BackendError, try_read
from app.services.cashflow import (
    next_income_date,
    read_cashflow,
    read_transactions,
    remaining,
)

INSTALLMENT_FIELDS = ("label", "due", "amount", "paidAmount", "pendingAmount", "status")


def borrowed_contract(ctx: AgentContext, contract_id: int) -> dict:
    """계약 번호는 LLM이 고르므로, 이 사용자가 빌린 약속인지 서버가 다시 본다."""
    for contract in ctx.backend.borrowed_contracts(ctx.user_id):
        if contract["contractId"] == contract_id:
            return contract
    raise BackendError("CONTRACT_NOT_FOUND")


@tool
def list_my_contracts(runtime: ToolRuntime[AgentContext]) -> list[dict]:
    """빌린 약속 목록과 진행 중인 변경 요청, 남은 요청 횟수를 본다."""
    ctx = runtime.context
    return [
        {key: contract[key] for key in ("contractId", "pendingChange", "limits")}
        for contract in ctx.backend.borrowed_contracts(ctx.user_id)
    ]


@tool
def get_installments(contract_id: int, runtime: ToolRuntime[AgentContext]) -> dict:
    """약속 하나의 남은 회차와 남은 돈 합계를 본다. contract_id는 list_my_contracts의 값."""
    ctx = runtime.context
    borrowed_contract(ctx, contract_id)
    items = ctx.backend.remaining_installments(contract_id)
    return {
        "contractId": contract_id,
        "installments": [{key: item[key] for key in INSTALLMENT_FIELDS} for item in items],
        "remainingAmount": sum(remaining(i) for i in items),
    }


@tool
def get_cashflow_summary(runtime: ToolRuntime[AgentContext]) -> dict:
    """지금 잔액, 최근 3달의 월별 입금 합계, 다음 돈이 들어올 날(nextIncomeDate)을 본다."""
    ctx = runtime.context
    cashflow = read_cashflow(ctx.backend, ctx.user_id, ctx.today)
    seen = try_read([], read_transactions, ctx.backend, ctx.user_id, ctx.today)
    expected = next_income_date(seen, ctx.today)
    return {**cashflow, "nextIncomeDate": expected and expected.isoformat()}
