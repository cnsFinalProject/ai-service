from unittest.mock import patch

import pytest

from tests.eval_runner import judge, run_case, unsupported
from tests.test_agent_loop import calls, save, schedule
from tests.test_tracing import ScriptedModel

TEXT = {"contract_id": 1, "reason": "1월에 들어올 돈이 모자라요", "message": "부탁드려요"}
LATER = schedule((1, "2027-02-27", 300000), (2, "2027-02-28", 300000))
READ = [("get_installments", {"contract_id": 1}), ("get_cashflow_summary", {})]


@pytest.fixture(autouse=True)
def no_wait():
    with patch("time.sleep"):
        yield


def contract(no: int) -> dict:
    return {
        "contractId": f"c{no}",
        "lenderId": f"L{no}",
        "lenderName": "가짜이름",
        "status": "REPAYING",
        "pendingChange": None,
        "limits": {},
        "rejections": [],
    }


def rows() -> list[dict]:
    return [
        {"no": no, "subNo": 1, "due": due, "amount": 300000, "paid": 0, "pending": 0}
        | {"status": "SCHEDULED"}
        for no, due in ((1, "2027-01-31"), (2, "2027-02-28"))
    ]


def case(balance: int = 100000, **patch_) -> dict:
    """validate_eval.build_input이 만드는 모양."""
    return {
        "today": "2027-01-24",
        "user": {"userId": "u1", "assistantEnabled": True},
        "contracts": [contract(1)],
        "installments": {"c1": rows()},
        "cashflow": {"balance": balance, "monthlyIn": {"2027-02": 700000}},
        "request": {"contractIds": ["c1"]},
    } | patch_


def run(data, sessions, checkpointer, *replies) -> dict:
    return run_case(data, sessions, checkpointer, ScriptedModel(replies=list(replies)), None, None)


def test_enough_money_never_calls_the_model(sessions, checkpointer):
    out = run(case(balance=900000), sessions, checkpointer)
    assert (out["screen"], out["llmCalled"]) == ("b2", False)
    assert out["draft"]["items"] == []


def test_draft_is_written_in_the_checker_format(sessions, checkpointer):
    plan = calls(LATER)
    out = run(case(), sessions, checkpointer, calls(*READ), plan, save(plan, TEXT))
    assert (out["screen"], out["run"]["status"]) == ("s4", "SUCCEEDED")
    assert out["draft"]["status"] == "READY"
    [item] = out["draft"]["items"]
    assert item["contractId"] == "c1"
    assert item["after"] == [[1, "2027-02-27", 300000], [2, "2027-02-28", 300000]]
    names = [c["name"] for c in out["toolCalls"]]
    assert names == [
        "get_installments",
        "get_cashflow_summary",
        "simulate_schedule",
        "save_draft",
    ]


def test_contract_that_cannot_be_read_is_reported(sessions, checkpointer):
    data = case(
        contracts=[contract(1), contract(2)],
        installments={"c1": rows(), "c2": rows()},
        request={"contractIds": ["c1", "c2"]},
        faults=[{"tool": "get_installments", "args": {"contractId": "c2"}, "error": "HTTP_500"}],
    )
    plan = calls(LATER)
    out = run(data, sessions, checkpointer, calls(*READ), plan, save(plan, TEXT))
    assert (out["screen"], out["draft"]["failed"]) == ("b5", ["c2"])


def test_refused_save_is_counted(sessions, checkpointer):
    data = case(faults=[{"tool": "save_draft", "error": "SUM_MISMATCH", "times": 1}])
    plan = calls(LATER)
    again = save(plan, TEXT | {"message": "다시 부탁드려요"})
    out = run(data, sessions, checkpointer, calls(*READ), plan, save(plan, TEXT), again)
    assert (out["run"]["status"], out["guard"]["sumFeedbackCount"]) == ("SUCCEEDED", 1)


def test_question_gets_the_answer_in_the_case(sessions, checkpointer):
    data = case(userAnswers=[{"topic": "NEXT_INCOME_DATE", "value": "2027-01-25"}])
    ask = calls(("ask_user", {"topic": "NEXT_INCOME_DATE"}))
    plan = calls(LATER)
    out = run(data, sessions, checkpointer, calls(*READ), ask, plan, save(plan, TEXT))
    assert out["asked"] == ["NEXT_INCOME_DATE"]
    assert out["run"]["status"] == "SUCCEEDED"


def test_rejection_event_changes_the_sent_draft(sessions, checkpointer):
    data = case(
        existingDrafts=[{"draftId": "d0", "status": "SENT", "contractIds": ["c1"]}],
        incomingEvents=[
            {"type": "change-answered", "draftId": "d0", "answer": "REJECTED", "reason": "안 돼요"}
        ],
    )
    out = run(data, sessions, checkpointer)
    assert (out["screen"], out["text"]) == ("b7", "거절했어요")
    assert out["events"] == {"pushCount": 0, "draftStatus": "REJECTED", "autoReplan": False}


def test_missing_features_are_not_run():
    assert unsupported(case(reviseText="더 미뤄 줘"))
    assert unsupported(case(memory=[{"question": "plan_style"}]))
    assert unsupported(case()) is None


def test_judge_keeps_the_lowest_score():
    item = {"after": [], "why": "이유", "message": "부탁"}
    model = ScriptedModel(
        replies=[
            calls().model_copy(update={"content": f'{{"score": {n}, "broken": []}}'})
            for n in (5, 3)
        ]
    )
    assert judge(model, "{why} {message}", "2027-01", [item, item])["score"] == 3
