from datetime import date

from app.clients.fake import FakeBackend
from app.services.cashflow import first_shortfall, read_cashflow, read_dues, remaining

TODAY = date(2027, 2, 21)
CASHFLOW = {
    "balance": 70000,
    "monthlyIn": {"2026-11": 200000, "2026-12": 210000, "2027-01": 190000},
}


def shortfall(backend, user_id, changed=None):
    dues, _ = read_dues(backend, user_id, changed)
    return first_shortfall(read_cashflow(backend, user_id, TODAY), dues, TODAY)


def test_finds_first_short_month():
    # 잔액 7만원, 2월 28일에 낼 돈 10만원
    assert shortfall(FakeBackend(), 7) == {"month": "2027-02", "amount": 30000}


def test_no_contract_or_enough_money_is_none():
    assert shortfall(FakeBackend(), 8) is None
    rich = FakeBackend()
    rich.balance[7] = 100000
    assert shortfall(rich, 7) is None


def test_changed_schedule_replaces_only_that_contract():
    split = [
        {"label": "2", "due": "2027-02-28", "amount": 70000},
        {"label": "2", "due": "2027-03-05", "amount": 30000},
        {"label": "3", "due": "2027-03-31", "amount": 100000},
    ]
    assert shortfall(FakeBackend(), 7, {1: split}) is None


def test_overdue_counts_now_and_income_starts_next_month():
    assert first_shortfall(CASHFLOW, [("2026-12-31", 1, 80000)], TODAY) == {
        "month": "2027-02",
        "amount": 10000,
    }
    # 3월에는 7만 + 20만 = 27만원까지, 해를 넘겨도 달 수만큼 더한다
    assert first_shortfall(CASHFLOW, [("2027-03-10", 1, 270000)], TODAY) is None
    assert first_shortfall(CASHFLOW, [("2027-03-10", 1, 270001)], TODAY)["amount"] == 1
    assert first_shortfall(CASHFLOW, [("2028-01-10", 1, 2270001)], TODAY)["amount"] == 1


def test_remaining_excludes_money_being_sent():
    assert remaining({"amount": 100000, "paidAmount": 20000, "pendingAmount": 30000}) == 50000
