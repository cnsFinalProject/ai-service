"""조회 도구 3개. 실명 · 거래 한 줄씩 · 거절 이유 원문은 돌려주지 않는다."""

from langchain.tools import ToolRuntime, tool

from app.agent.context import AgentContext
from app.clients import BackendError
from app.services.cashflow import read_cashflow, remaining
from app.services.memories import told_income_date

INSTALLMENT_FIELDS = ("label", "due", "amount", "paidAmount", "pendingAmount", "status")


def borrowed_contract(ctx: AgentContext, contract_id: int) -> dict:
    """계약 번호는 LLM이 고르므로, 이 사용자가 빌린 약속인지 서버가 다시 본다."""
    for contract in ctx.backend.borrowed_contracts(ctx.user_id):
        if contract["contractId"] == contract_id:
            return contract
    raise BackendError("CONTRACT_NOT_FOUND")


PENDING_FIELDS = ("changeId", "type", "status")


@tool
def list_my_contracts(runtime: ToolRuntime[AgentContext]) -> list[dict]:
    """빌린 약속 목록과 진행 중인 변경 요청, 남은 요청 횟수를 본다."""
    ctx = runtime.context
    return [
        {
            "contractId": contract["contractId"],
            # 요청에 적은 말에는 이름이나 계좌가 있을 수 있어 LLM에 보내지 않는다
            "pendingChange": contract["pendingChange"]
            and {k: v for k, v in contract["pendingChange"].items() if k in PENDING_FIELDS},
            "limits": contract["limits"],
        }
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
    """지금 잔액, 최근 3달의 월별 입금 합계, 다음 돈이 들어올 것 같은 날(nextIncomeDate)을 본다.

    사용자가 입금일을 알려 줬으면 nextIncomeDate는 그날이다.
    nextIncomeDate를 못 찾으면 lateIncomeDate에 늦게 잡은 날을 준다. 계산도 그날로 한다.
    사용자가 기억해 달라고 한 입금일이 있으면 rememberedIncomeDate로 같이 준다
    (answer = 답, remembered = 그 답을 한 날).
    """
    ctx = runtime.context
    told = ctx.told_income or told_income_date(ctx.memories, ctx.today)
    summary = read_cashflow(ctx.backend, ctx.user_id, ctx.today, told, assume_late_income=True)
    for key in ("incomeDay", "incomeAmount", "receivedThisMonth"):
        del summary[key]  # 계산에만 쓴다. 모델은 안 본다
    memory = ctx.memories.get((None, "NEXT_INCOME_DATE"))
    if memory and not memory.is_past(ctx.today):
        summary["rememberedIncomeDate"] = {
            "remembered": str(memory.since),
            "answer": memory.value,
        }
    return summary
