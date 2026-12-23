"""조회 도구 3개. 실명 · 거래 한 줄씩 · 거절 이유 원문은 돌려주지 않는다."""

from langchain.tools import ToolRuntime, tool

from app.agent.context import AgentContext
from app.clients import BackendError
from app.services.cashflow import last_full_months, monthly_income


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
    # 계약 번호는 LLM이 고르므로, 이 사용자가 빌린 약속인지 서버가 다시 본다
    if contract_id not in {c["contractId"] for c in ctx.backend.borrowed_contracts(ctx.user_id)}:
        raise BackendError("CONTRACT_NOT_FOUND")
    items = ctx.backend.remaining_installments(contract_id)
    return {
        "contractId": contract_id,
        "installments": items,
        "remainingAmount": sum(i["amount"] - i["paidAmount"] for i in items),
    }


@tool
def get_cashflow_summary(runtime: ToolRuntime[AgentContext]) -> dict:
    """지금 잔액과 최근 3달의 월별 입금 합계를 본다."""
    ctx = runtime.context
    months = last_full_months(ctx.today)
    transactions, cursor = [], None
    while True:
        page = ctx.backend.transactions_page(
            ctx.user_id, f"{months[0]}-01", ctx.today.isoformat(), cursor
        )
        transactions += page["items"]
        cursor = page["nextCursor"]
        if cursor is None:
            break
    return {
        "balance": ctx.backend.repayment_outlook(ctx.user_id)["balance"],
        "monthlyIn": monthly_income(transactions, months),
    }
