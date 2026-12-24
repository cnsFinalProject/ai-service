"""LLM이 채우는 요청안. 회차 · 날짜 · 금액은 planId로 서버에서 찾으므로 여기에 없다."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


class DraftItemProposal(BaseModel):
    """약속 하나를 왜 바꾸는지와 빌려준 사람에게 보낼 말."""

    model_config = ConfigDict(extra="forbid")

    contract_id: int = Field(description="simulate_schedule에 넣은 계약 번호")
    # 길이는 tb_asst_drft_artcl_d의 chg_rsn_cn(300) · msg_cn(100)과 같다
    reason: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
    ] = Field(description="이 약속을 이렇게 바꾼 이유. 빌린 사람이 읽는다")
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ] = Field(description="빌려준 사람에게 보낼 부탁 한마디")


class DraftProposal(BaseModel):
    """상환 일정 변경 요청안. 금액과 날짜는 적지 않고 plan_id로만 가리킨다."""

    # extra="forbid"를 켜면 LangChain이 도구에 넣는 runtime까지 막혀 save_draft가 늘 실패한다

    plan_id: str = Field(min_length=1, description="simulate_schedule이 돌려준 planId 그대로")
    items: list[DraftItemProposal] = Field(min_length=1, description="바꿀 약속마다 하나씩")

    @field_validator("items")
    @classmethod
    def one_item_per_contract(cls, items: list[DraftItemProposal]) -> list[DraftItemProposal]:
        if len({item.contract_id for item in items}) != len(items):
            raise ValueError("같은 약속이 두 번 들어 있어요. 약속마다 하나만 적어 주세요")
        return items
