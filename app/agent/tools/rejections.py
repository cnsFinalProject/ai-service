"""과거 거절 사유 찾기 도구 (RAG)."""

from langchain.tools import ToolRuntime, tool
from openai import OpenAIError

from app.agent.context import AgentContext
from app.agent.tools.read import borrowed_contract
from app.clients import BackendError
from app.services.rejections import search_rejections


@tool
def search_past_rejections(
    contract_id: int, query: str, runtime: ToolRuntime[AgentContext]
) -> dict:
    """이 약속의 빌려준 사람이 예전에 변경 요청을 거절한 이유 중 비슷한 것을 3개까지 찾는다.

    query에는 보내려는 요청을 한 문장으로 쓴다. 예: 3월 회차를 한 달 미뤄 달라
    """
    ctx = runtime.context
    lender_id = borrowed_contract(ctx, contract_id)["lenderId"]
    # 같은 사람과 맺은 다른 약속의 거절도 본다
    rejections = [
        r
        for contract in ctx.backend.borrowed_contracts(ctx.user_id)
        if contract["lenderId"] == lender_id
        for r in contract["rejections"]
    ]
    try:
        reasons = search_rejections(
            ctx.sessions, ctx.embedder, ctx.user_id, lender_id, rejections, query
        )
    except OpenAIError as e:
        # 참고 자료일 뿐이라 못 찾아도 실행은 이어 간다
        raise BackendError("REJECTION_SEARCH_FAILED") from e
    return {"reasons": reasons}
