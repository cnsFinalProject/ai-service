from datetime import date

import pytest

from app.clients.fake import FakeBackend
from app.services.cashflow import (
    can_postpone,
    check_due_date,
    first_shortfall,
    read_cashflow,
    read_dues,
    remaining,
)

TODAY = date(2027, 2, 21)
CASHFLOW = {
    "balance": 70000,
    "monthlyIn": {"2026-11": 200000, "2026-12": 210000, "2027-01": 190000},
    "nextIncomeDate": "2027-03-05",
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


def test_overdue_counts_now_and_income_repeats_monthly():
    assert first_shortfall(CASHFLOW, [("2026-12-31", 1, 80000)], TODAY) == {
        "month": "2027-02",
        "amount": 10000,
    }
    # 3월에는 7만 + 20만 = 27만원까지, 해를 넘겨도 달 수만큼 더한다
    assert first_shortfall(CASHFLOW, [("2027-03-10", 1, 270000)], TODAY) is None
    assert first_shortfall(CASHFLOW, [("2027-03-10", 1, 270001)], TODAY)["amount"] == 1
    assert first_shortfall(CASHFLOW, [("2028-01-10", 1, 2270001)], TODAY)["amount"] == 1


def test_income_counts_only_from_its_day():
    payday_25 = CASHFLOW | {"nextIncomeDate": "2027-02-25"}
    # 이번 달 25일에 들어올 돈은 28일에 갚을 돈으로 센다
    assert first_shortfall(payday_25, [("2027-02-28", 1, 270000)], TODAY) is None
    assert first_shortfall(payday_25, [("2027-02-24", 1, 70001)], TODAY)["amount"] == 1
    # 3월 25일 입금은 3월 5일에 아직 없다
    assert first_shortfall(payday_25, [("2027-03-05", 1, 270001)], TODAY)["amount"] == 1
    assert first_shortfall(payday_25, [("2027-03-25", 1, 470000)], TODAY) is None


def test_month_end_income_stays_at_month_end():
    month_end = CASHFLOW | {"nextIncomeDate": "2027-02-28"}
    assert first_shortfall(month_end, [("2027-03-30", 1, 270001)], TODAY)["amount"] == 1
    assert first_shortfall(month_end, [("2027-03-31", 1, 470000)], TODAY) is None


@pytest.mark.parametrize(
    ("days", "today", "income_day"),
    [
        # 30일에 받는 돈은 2월에 2/28이어도 3월에는 30일이다
        (("2026-10-30", "2026-11-30", "2026-12-30", "2027-01-30"), date(2027, 1, 31), 30),
        (("2026-12-30", "2027-01-30", "2027-02-28"), date(2027, 3, 1), 30),
        (("2026-11-30", "2026-12-31", "2027-01-31"), date(2027, 2, 1), 31),
        # 1일에 받을 돈을 12/31에 당겨 받아도 말일이 아니다
        (("2026-12-01", "2026-12-31", "2027-02-01"), date(2027, 3, 2), 1),
        (("2026-12-01", "2027-01-01", "2027-01-31"), date(2027, 3, 2), 1),
        (("2026-11-30", "2027-01-01", "2027-02-01"), date(2027, 3, 2), 1),
    ],
)
def test_income_day_keeps_the_original_day(days, today, income_day):
    backend = FakeBackend()
    backend.balance[1] = 70000
    backend.transactions[1] = [
        {"direction": "IN", "date": d, "amount": 200000, "isBarobaro": False} for d in days
    ]
    assert read_cashflow(backend, 1, today)["incomeDay"] == income_day


def test_one_big_deposit_is_not_counted_as_next_months_income():
    """월급 20만 원 사이에 500만 원이 한 번 들어왔어도 다음 달에는 20만 원만 들어온다고 본다."""
    backend = FakeBackend()
    backend.balance[1] = 70000
    backend.transactions[1] = [
        {"direction": "IN", "date": d, "amount": amount, "isBarobaro": False}
        for d, amount in [
            ("2026-11-10", 200000),
            ("2026-12-10", 200000),
            ("2027-01-10", 200000),
            ("2027-01-20", 5000000),
        ]
    ]
    cashflow = read_cashflow(backend, 1, TODAY)
    assert cashflow["incomeAmount"] == 200000
    short = first_shortfall(cashflow, [("2027-03-15", 1, 1500000)], TODAY)
    assert short == {"month": "2027-03", "amount": 1230000}


def test_irregular_income_counts_the_smallest_month_at_month_end():
    backend = FakeBackend()
    backend.balance[1] = 70000
    days = [("2026-11-03", 300000), ("2026-12-19", 200000), ("2027-01-27", 500000)]

    def read(*more):
        backend.transactions[1] = [
            {"direction": "IN", "date": day, "amount": amount, "isBarobaro": False}
            for day, amount in [*days, *more]
        ]
        return read_cashflow(backend, 1, TODAY, assume_late_income=True)

    cashflow = read()
    assert (cashflow["nextIncomeDate"], cashflow["lateIncomeDate"]) == (None, "2027-02-28")
    assert first_shortfall(cashflow, [("2027-02-27", 1, 70001)], TODAY)["amount"] == 1
    assert first_shortfall(cashflow, [("2027-03-30", 1, 270001)], TODAY)["amount"] == 1
    assert first_shortfall(cashflow, [("2027-03-31", 1, 470000)], TODAY) is None
    # 이번 달 몫이 이미 잔액에 들어 있으면 두 번 세지 않는다
    assert read(("2027-02-08", 200000))["lateIncomeDate"] == "2027-03-31"
    # 일부만 들어왔으면 이번 달에는 나머지만 더 들어온다고 본다
    part = read(("2027-02-08", 150000))
    assert part["lateIncomeDate"] == "2027-02-28"
    assert first_shortfall(part, [("2027-02-28", 1, 120001)], TODAY)["amount"] == 1
    assert first_shortfall(part, [("2027-03-31", 1, 320001)], TODAY)["amount"] == 1


def test_unconfirmed_income_does_not_hide_a_shortfall():
    backend = FakeBackend()
    backend.balance[7] = 70000
    days = [("2026-11-03", 300000), ("2026-12-19", 200000), ("2027-01-27", 500000)]
    backend.transactions[7] = [
        {"direction": "IN", "date": day, "amount": amount, "isBarobaro": False}
        for day, amount in days
    ]
    # 알림과 첫 확인. 2/28에 낼 돈 10만원, 입금일은 아직 물어보지 않았다
    assert check_due_date(backend, 7, "2027-02-28", TODAY) == (100000, 70000)
    assert shortfall(backend, 7) == {"month": "2027-02", "amount": 30000}


@pytest.mark.parametrize(
    ("dues", "possible"),
    [
        ([("2027-02-28", 1, 100000)], False),  # 한 번에 갚는 약속
        ([("2027-02-28", 1, 100000), ("2027-03-31", 1, 100000)], True),
        ([("2027-02-22", 1, 50000), ("2027-02-28", 1, 50000)], False),  # 마지막 회차에서 모자란다
        # 약속 1은 못 미뤄도 그 전에 낼 약속 2를 미루면 된다
        ([("2027-02-25", 2, 50000), ("2027-02-28", 1, 50000), ("2027-03-31", 2, 50000)], True),
        # 모자라는 날 뒤의 회차는 미뤄도 소용없다
        ([("2027-02-28", 1, 100000), ("2027-03-05", 2, 1), ("2027-03-31", 2, 1)], False),
        ([("2027-02-28", 3, 100000), ("2027-03-31", 3, 1)], False),  # 변경 요청이 진행 중인 약속
        ([("2027-02-10", 1, 100000)], False),  # 연체된 마지막 회차
        ([("2027-02-10", 1, 50000), ("2027-02-15", 1, 50000)], False),  # 둘 다 오늘 낼 돈이다
        ([("2027-02-10", 1, 100000), ("2027-03-31", 1, 100000)], True),
    ],
)
def test_last_installment_cannot_be_postponed(dues, possible):
    assert can_postpone(CASHFLOW, dues, {1, 2}, TODAY) is possible


def test_income_on_the_30th_counts_on_march_30th():
    cashflow = CASHFLOW | {"nextIncomeDate": "2027-02-28", "incomeDay": 30}
    assert first_shortfall(cashflow, [("2027-03-29", 1, 270001)], TODAY)["amount"] == 1
    assert first_shortfall(cashflow, [("2027-03-30", 1, 470000)], TODAY) is None


def test_worst_day_of_the_first_short_month():
    dues = [("2027-03-03", 1, 100000), ("2027-03-31", 1, 100000), ("2027-04-01", 1, 900000)]
    assert first_shortfall(CASHFLOW, dues, TODAY) == {"month": "2027-03", "amount": 30000}


def test_remaining_excludes_money_being_sent():
    assert remaining({"amount": 100000, "paidAmount": 20000, "pendingAmount": 30000}) == 50000
