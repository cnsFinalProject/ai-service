import json
from datetime import date
from itertools import count
from types import SimpleNamespace

import pytest
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.messages import AIMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from app.agent.context import AgentContext
from app.agent.loop import build_agent
from app.agent.tools.read import get_cashflow_summary, get_installments, list_my_contracts
from app.agent.tools.rejections import search_past_rejections
from app.agent.tools.save import DraftCheckFailed, save_draft
from app.agent.tools.simulate import simulate_schedule
from app.clients import BackendError
from app.clients.fake import LIMITS, FakeBackend
from app.services.memories import Remembered

CALL_NO = count()
TEXT = {"contract_id": 1, "reason": "2월에 들어올 돈이 모자라요", "message": "부탁드려요"}


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        assert kwargs["tool_choice"] == "any"
        return self


def calls(*tool_calls: tuple[str, dict]) -> AIMessage:
    """LLM이 한 번에 낸 도구 호출들."""
    message = AIMessage("")
    message.tool_calls = [
        {"name": name, "args": args, "id": f"{name}-{next(CALL_NO)}", "type": "tool_call"}
        for name, args in tool_calls
    ]
    return message


def schedule(*rows, contract_id=1):
    lines = [{"label": str(no), "due": due, "amount": amount} for no, due, amount in rows]
    return ("simulate_schedule", {"schedules": [{"contract_id": contract_id, "rows": lines}]})


SPLIT = schedule((2, "2027-02-28", 70000), (2, "2027-03-05", 30000), (3, "2027-03-31", 100000))
POSTPONE_LATE = schedule((2, "2027-03-05", 100000), (3, "2027-04-30", 100000))


def save(simulated: AIMessage, *items: dict, nth: int = 0) -> AIMessage:
    """앞에서 계산한 일정을 저장하는 호출."""
    plan_id = f"plan-{simulated.tool_calls[nth]['id']}"
    return calls(("save_draft", {"plan_id": plan_id, "items": list(items) or [TEXT]}))


def finish() -> list[AIMessage]:
    simulated = calls(SPLIT)
    return [simulated, save(simulated)]


def run(
    *replies: AIMessage,
    backend: FakeBackend | None = None,
    user_id: int = 7,
    memories: dict | None = None,
):
    context = AgentContext(user_id, date(2027, 2, 21), backend or FakeBackend(), memories or {})
    result = build_agent(FakeModel(messages=iter(replies))).invoke(
        {"messages": [("user", "요청안 만들어 줘요")]}, context=context
    )
    results = [json.loads(m.content) for m in result["messages"] if type(m) is ToolMessage]
    return result, results


def test_loop_reads_then_saves():
    result, results = run(
        calls(("list_my_contracts", {})),
        calls(("get_installments", {"contract_id": 1}), ("get_cashflow_summary", {})),
        *finish(),
    )

    assert results[0] == [{"contractId": 1, "pendingChange": None, "limits": LIMITS}]
    assert results[1]["remainingAmount"] == 200000
    # 이번 달 · 나간 돈 · 앱 안에서 받은 돈은 빠지고, 다음 쪽 거래까지 더해진다
    assert results[2] == {
        "balance": 70000,
        "monthlyIn": {"2026-11": 200000, "2026-12": 210000, "2027-01": 190000},
        "nextIncomeDate": "2027-03-05",
        "lateIncomeDate": None,
    }
    assert results[-1] == {"ok": True}
    item = result["draft"]["items"][0]
    assert (item["contractId"], item["reason"]) == (1, TEXT["reason"])
    assert item["after"][1] == {"label": "2", "due": "2027-03-05", "amount": 30000}


def test_model_cannot_see_or_set_user_id():
    tools = [list_my_contracts, get_installments, get_cashflow_summary]
    for tool in [*tools, search_past_rejections, simulate_schedule, save_draft]:
        assert set(tool.tool_call_schema.model_json_schema().get("properties", {})) <= {
            "contract_id",
            "query",
            "schedules",
            "plan_id",
            "items",
        }


def test_other_users_contract_is_refused():
    _, results = run(calls(("get_installments", {"contract_id": 2})), *finish())
    assert results[:1] == [{"ok": False, "code": "CONTRACT_NOT_FOUND", "retryable": False}]


def test_backend_failure_goes_back_to_model():
    class DownBackend(FakeBackend):
        def repayment_outlook(self, user_id):
            self.repayment_outlook = super().repayment_outlook  # 다음 호출부터는 된다
            raise BackendError("UPSTREAM_UNAVAILABLE", retryable=True)

    result, results = run(calls(("get_cashflow_summary", {})), *finish(), backend=DownBackend())
    assert results[0] == {"ok": False, "code": "UPSTREAM_UNAVAILABLE", "retryable": True}
    assert result["draft"]


def test_cashflow_tells_the_next_income_date():
    _, results = run(calls(("get_cashflow_summary", {})), *finish())
    assert results[0]["nextIncomeDate"] == "2027-03-05"

    backend = FakeBackend()
    backend.transactions = {7: []}
    _, results = run(calls(("get_cashflow_summary", {})), *finish(), backend=backend)
    assert results[0]["nextIncomeDate"] is None
    assert "balance" in results[0]


def test_cashflow_reads_transactions_once():
    class CountingBackend(FakeBackend):
        reads = 0

        def transactions_page(self, user_id, start, end, cursor=None):
            self.reads += cursor is None
            return super().transactions_page(user_id, start, end, cursor)

    without, summary = CountingBackend(), CountingBackend()
    run(*finish(), backend=without)
    run(calls(("get_cashflow_summary", {})), *finish(), backend=summary)
    assert summary.reads - without.reads == 1


@pytest.mark.parametrize(
    ("value", "shown"), [("3/4", True), ("2/10", False), ("2027-02-10", False)]
)
def test_cashflow_tells_the_remembered_income_date(value, shown):
    """답한 날도 같이 주고, 지난 날짜를 기억한 답은 넘기지 않는다."""
    memories = {(None, "NEXT_INCOME_DATE"): Remembered(value, date(2027, 2, 1))}
    _, results = run(calls(("get_cashflow_summary", {})), *finish(), memories=memories)
    expected = {"remembered": "2027-02-01", "answer": value} if shown else None
    assert results[0].get("rememberedIncomeDate") == expected
    # 일정 계산이 쓰는 날과 모델이 보는 날이 같아야 한다
    assert (results[0]["nextIncomeDate"] == "2027-03-04") is shown


def test_plan_uses_the_remembered_income_date():
    """입금일이 3/10이라고 했으면 3/5에 낼 3만 원은 모자란다."""
    _, results = run(*finish())
    assert results[0]["shortfall"] is None

    memories = {(None, "NEXT_INCOME_DATE"): Remembered("3/10", date(2027, 2, 1))}
    after_income = calls(
        schedule((2, "2027-02-28", 70000), (2, "2027-03-10", 30000), (3, "2027-03-31", 100000))
    )
    _, results = run(calls(SPLIT), after_income, save(after_income), memories=memories)
    assert results[0]["shortfall"] == {"month": "2027-03", "amount": 30000}
    assert results[-1] == {"ok": True}


def test_same_call_twice_is_blocked():
    _, results = run(
        calls(("get_installments", {"contract_id": 1})),
        calls(("get_installments", {"contract_id": 1})),
        *finish(),
    )
    assert results[0]["contractId"] == 1
    assert results[1]["code"] == "DUPLICATE_CALL"


def test_limits_stop_the_run():
    with pytest.raises(ModelCallLimitExceededError):
        run(*[calls(("get_installments", {"contract_id": n})) for n in range(11)])
    with pytest.raises(ToolCallLimitExceededError):
        run(calls(*[("get_installments", {"contract_id": n}) for n in range(16)]))


def test_simulate_keeps_numbers_on_server():
    # 한 번에 두 개를 계산해도 둘 다 남는다
    simulated = calls(SPLIT, POSTPONE_LATE)
    result, results = run(simulated, save(simulated))

    ok = {"sumSame": True, "lastDaySame": True, "payable": True}
    assert results[0]["checks"] == ok
    assert results[0]["shortfall"] is None
    assert results[1]["checks"] == {**ok, "lastDaySame": False}
    assert set(result["plans"]) == {results[0]["planId"], results[1]["planId"]}
    saved = result["plans"][results[0]["planId"]]["schedules"][0]
    assert saved["contractId"] == 1
    assert saved["after"][1] == {"label": "2", "due": "2027-03-05", "amount": 30000}
    assert saved["before"][0]["amount"] == 100000


def last_result(*replies, backend=None):
    """요청안 없이 끝난 실행의 마지막 도구 결과. 글로 답하면 루프가 멈춘다."""
    result, results = run(*replies, AIMessage("끝"), backend=backend)
    assert not result.get("draft")
    return results[-1]


def test_simulate_refuses_broken_or_locked_schedule():
    def code(call, backend=None):
        return last_result(calls(call), backend=backend)["code"]

    assert code(schedule((2, "2027-03-05", 100000))) == "INVALID_SCHEDULE"
    twice = {"schedules": SPLIT[1]["schedules"] * 2}
    assert code(("simulate_schedule", twice)) == "INVALID_SCHEDULE"
    assert code(schedule((1, "2027-03-05", 500000), contract_id=2)) == "CONTRACT_NOT_FOUND"

    pending = FakeBackend()
    pending.contracts[7][0]["pendingChange"] = {"changeId": 5}
    assert code(SPLIT, pending) == "CHANGE_PENDING"
    sending = FakeBackend()
    sending.installments[1][0]["pendingAmount"] = 100000
    assert code(SPLIT, sending) == "REPAYMENT_IN_PROGRESS"


def test_save_needs_real_plan_and_its_contracts():
    made_up = calls(("save_draft", {"plan_id": "plan-1", "items": [TEXT]}))
    assert last_result(made_up)["code"] == "PLAN_NOT_FOUND"
    simulated = calls(SPLIT)
    other = save(simulated, TEXT, {**TEXT, "contract_id": 2})
    assert last_result(simulated, other)["code"] == "PLAN_MISMATCH"


def test_amount_written_by_model_goes_back_as_error():
    simulated = calls(SPLIT)
    with_amount = save(simulated, {**TEXT, "amount": 70000})
    context = AgentContext(7, date(2027, 2, 21), FakeBackend())
    model = FakeModel(messages=iter([simulated, with_amount, save(simulated)]))
    result = build_agent(model).invoke({"messages": [("user", "요청안")]}, context=context)
    assert "amount" in result["messages"][4].content
    assert result["draft"]


def test_save_checks_again_with_latest_data():
    class SentMeanwhile(FakeBackend):
        reads = 0

        def remaining_installments(self, contract_id):
            self.reads += 1
            items = super().remaining_installments(contract_id)
            return items if self.reads == 1 else [{**items[0], "pendingAmount": 100000}, items[1]]

    assert last_result(*finish(), backend=SentMeanwhile())["code"] == "REPAYMENT_IN_PROGRESS"


def test_only_unknown_income_skips_the_payable_check():
    class Poor(FakeBackend):
        def repayment_outlook(self, user_id):
            return {"balance": -10_000_000}

    class PoorWithoutIncome(Poor):
        def transactions_page(self, *args):
            return {"items": [], "nextCursor": None}

    simulated = calls(SPLIT)
    assert last_result(simulated, save(simulated), backend=Poor())["code"] == "CHECK_FAILED"

    result, results = run(*finish(), backend=PoorWithoutIncome())
    assert results[0]["incomeUnknown"] is True
    assert results[0]["shortfall"] is not None
    assert result["draft"]["warnings"] == [{"code": "INCOME_UNKNOWN"}]


def test_irregular_income_warns_instead_of_failing():
    class Irregular(FakeBackend):
        def repayment_outlook(self, user_id):
            return {"balance": -10_000_000}

        def transactions_page(self, *args):
            days = ["2026-11-03", "2026-12-19", "2027-01-27"]
            item = {"direction": "IN", "amount": 300000, "isBarobaro": False}
            return {"items": [{**item, "date": day} for day in days], "nextCursor": None}

    result, results = run(*finish(), backend=Irregular())
    assert results[0]["incomeUnknown"] is True
    assert result["draft"]["warnings"] == [{"code": "INCOME_UNKNOWN"}]


def test_check_failure_is_fed_back_twice_then_fails():
    late = calls(POSTPONE_LATE)
    # 말만 바꿔 다시 저장해도 같은 일정이면 또 실패로 센다
    tries = [save(late, {**TEXT, "message": f"부탁 {n}"}) for n in range(3)]
    simulated = calls(SPLIT)
    result, results = run(late, *tries[:2], simulated, save(simulated))
    assert [r.get("code") for r in results[1:3]] == ["CHECK_FAILED"] * 2
    assert result["draft"]["checks"] == {"sumSame": True, "lastDaySame": True, "payable": True}

    # 인자 형식이 틀린 호출은 실패 횟수에 넣지 않는다
    too_long = save(late, {**TEXT, "message": "가" * 101})
    with pytest.raises(DraftCheckFailed):
        run(late, too_long, *tries)


def test_message_of_a_pending_change_is_not_shown_to_the_model():
    change = {"changeId": 5, "type": "POSTPONE", "status": "PENDING"}
    backend = FakeBackend()
    backend.contracts[7][0]["pendingChange"] = change | {"message": "계좌 110-1234-567890"}
    runtime = SimpleNamespace(context=AgentContext(7, date(2027, 2, 21), backend, {}))
    assert list_my_contracts.func(runtime)[0]["pendingChange"] == change
