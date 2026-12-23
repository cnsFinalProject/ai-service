import pytest
from pydantic import ValidationError

from app.schemas.draft import DraftProposal

ITEM = {"contract_id": 1, "reason": "월급이 3/5에 들어와요", "message": "나눠 갚아도 될까요?"}
GOOD = {"plan_id": "plan-1", "items": [ITEM]}


@pytest.mark.parametrize(
    "bad",
    [
        {**GOOD, "items": [{**ITEM, "amount": 70000}]},  # LLM이 금액을 적음
        {**GOOD, "items": [ITEM, ITEM]},  # 같은 약속 두 번
        {**GOOD, "items": [{**ITEM, "reason": "  "}]},
        {**GOOD, "items": [{**ITEM, "message": "가" * 101}]},
        {**GOOD, "items": []},
    ],
)
def test_rejects_bad_draft(bad):
    with pytest.raises(ValidationError):
        DraftProposal.model_validate(bad)
