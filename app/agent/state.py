import operator
from typing import Annotated, NotRequired

from langchain.agents import AgentState


class AssistantState(AgentState):
    """체크포인터가 메시지와 함께 저장하는 값. 질문하고 멈췄다 이어도 planId를 찾을 수 있다."""

    # planId → {schedules, checks, shortfall}. 한 번에 여러 개를 계산해도 서로 덮지 않게 합친다
    plans: NotRequired[Annotated[dict[str, dict], operator.or_]]
    # save_draft가 저장한 요청안. 한 번에 두 번 저장하면 먼저 것만 남긴다
    draft: NotRequired[Annotated[dict | None, lambda old, new: old or new]]
    # decline_request가 부탁을 거절했는지
    declined: NotRequired[Annotated[bool, operator.or_]]
