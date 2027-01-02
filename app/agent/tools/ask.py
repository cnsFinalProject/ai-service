"""사용자에게 묻고 답이 올 때까지 루프를 멈추는 도구."""

from typing import Literal

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import interrupt

from app.agent.context import AgentContext
from app.agent.state import AssistantState
from app.agent.tools.read import borrowed_contract
from app.agent.tools.simulate import refuse
from app.clients import try_read
from app.services.cashflow import (
    first_shortfall,
    next_income_date,
    read_cashflow,
    read_dues,
    read_transactions,
)
from app.services.memories import told_income_date

MAX_QUESTIONS = 3
UNKNOWN = "잘 모르겠어요"


@tool
def ask_user(
    topic: Literal["NEXT_INCOME_DATE", "SHARE_DELAY"],
    runtime: ToolRuntime[AgentContext, AssistantState],
    contract_id: int | None = None,
) -> dict:
    """조회로 알 수 없는 것을 사용자에게 묻고 답을 기다린다. 한 번에 하나씩, 모두 3번까지.

    NEXT_INCOME_DATE: 다음 돈이 들어오는 날. contract_id를 적지 않는다.
    SHARE_DELAY: 모자라는 달에 갚을 다른 약속도 같이 미뤄도 되는지. contract_id에 그 약속을 적는다.
    """
    ctx = runtime.context
    # 질문 글은 서버가 정한다. LLM이 쓴 글이 사용자 화면에 질문으로 뜨지 않게 한다
    if topic == "NEXT_INCOME_DATE":
        # 거래내역을 못 읽어서 묻는 것일 수도 있다. 그때는 날짜 보기 없이 묻는다
        seen = try_read([], read_transactions, ctx.backend, ctx.user_id, ctx.today)
        guess = next_income_date(seen, ctx.today)
        question = {
            "topic": topic,
            "lenderId": None,
            "text": "다음 돈은 언제 들어와요?",
            "chips": [f"{guess.month}/{guess.day} 월급", UNKNOWN] if guess else [UNKNOWN],
        }
    else:
        if contract_id is None:
            return refuse("CONTRACT_REQUIRED", ["같이 미룰 약속의 contract_id를 적는다"])
        lender_id = borrowed_contract(ctx, contract_id)["lenderId"]
        due = _due_in_short_month(ctx)
        if contract_id in ctx.chosen or contract_id not in due or len(due) < 2:
            return refuse("NOTHING_TO_SHARE", ["모자라는 달에 갚을 다른 약속이 아니다"])
        question = {
            "topic": topic,
            "lenderId": lender_id,
            "text": "다른 약속도 같이 바꿀까요?",
            "chips": ["같이 미뤄도 돼요", "이 약속만 바꿔요", UNKNOWN],
        }
    memory = ctx.memories.get((question["lenderId"], topic))
    if memory and not memory.is_past(ctx.today):
        return {"ok": True, "remembered": str(memory.since), "answer": memory.value}
    if _asked(runtime.state["messages"]) >= MAX_QUESTIONS:
        return refuse("QUESTION_LIMIT", ["더 물을 수 없다. 아는 값으로 만든다"])
    # 답이 오면 이 함수가 처음부터 다시 돈다. 여기까지는 읽기만 해야 한다
    return {"ok": True, "answer": interrupt(question)}


def _asked(messages: list) -> int:
    """사용자에게 실제로 물은 횟수. 기억한 답("remembered")은 세지 않는다."""
    return sum(
        isinstance(m, ToolMessage)
        and m.name == "ask_user"
        and m.content.startswith('{"ok": true, "answer"')
        for m in messages
    )


def _due_in_short_month(ctx: AgentContext) -> set[int]:
    """모자라는 달까지 갚을 돈이 남은 약속들. 연체된 회차도 그달에 낼 돈이다."""
    dues, _ = read_dues(ctx.backend, ctx.user_id)
    told = ctx.told_income or told_income_date(ctx.memories, ctx.today)
    cashflow = read_cashflow(ctx.backend, ctx.user_id, ctx.today, told, assume_late_income=True)
    shortfall = first_shortfall(cashflow, dues, ctx.today)
    if shortfall is None:
        return set()
    return {contract_id for due, contract_id, _ in dues if due[:7] <= shortfall["month"]}
