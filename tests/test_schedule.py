from datetime import date

import pytest

from app.clients.fake import FakeBackend
from app.services.schedule import run_checks, schedule_errors

TODAY = date(2027, 2, 21)
BEFORE = FakeBackend().installments[1]  # 2회차 2/28 10만원, 3회차 3/31 10만원


def rows(*lines):
    return [{"label": str(no), "due": due, "amount": amount} for no, due, amount in lines]


SPLIT = rows((2, "2027-02-28", 70000), (2, "2027-03-05", 30000), (3, "2027-03-31", 100000))


def test_split_is_allowed():
    assert schedule_errors(BEFORE, SPLIT, TODAY) == []


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        (rows((2, "2027-02-28", 200000)), "빠졌다"),
        (SPLIT + rows((9, "2027-04-01", 1)), "이미 끝난"),
        (rows((2, "2027-03-05", 0), (3, "2027-03-31", 200000)), "0보다"),
        (rows((2, "2027-02-20", 100000), (3, "2027-03-31", 100000)), "이른 날짜"),
        (rows((2, "2027-04-01", 100000), (3, "2027-03-31", 100000)), "늘어나야"),
        (rows(*[(2, "2027-03-05", 1)] * 24, (3, "2027-03-31", 100000)), "24줄"),
        (rows((2, "2027-02-28", 100000), (3, "2027-03-31", 100000)), "지금 일정과 같다"),
        (rows((2, "2027-02-28", 70000), (3, "2027-03-31", 130000)), "회차끼리 금액을 옮길 수 없다"),
    ],
)
def test_rule_violations(changed, reason):
    assert reason in " ".join(schedule_errors(BEFORE, changed, TODAY))


def test_split_rows_cannot_be_merged():
    second = {**BEFORE[0], "label": "2-2", "due": "2027-03-05"}
    split = [{**BEFORE[0], "label": "2-1"}, second, BEFORE[1]]
    merged = rows(("2-1", "2027-03-05", 200000), (3, "2027-03-31", 100000))
    assert "빠졌다: ['2-2']" in " ".join(schedule_errors(split, merged, TODAY))


def test_checks():
    ok = {"sumSame": True, "lastDaySame": True, "payable": True}
    assert run_checks({1: BEFORE}, {1: SPLIT}, None) == ok
    less = rows((2, "2027-03-05", 100000), (3, "2027-03-31", 90000))
    assert run_checks({1: BEFORE}, {1: less}, None) == {**ok, "sumSame": False}
    later = rows((2, "2027-03-05", 100000), (3, "2027-04-30", 100000))
    assert run_checks({1: BEFORE}, {1: later}, None) == {**ok, "lastDaySame": False}
    # 약속 여러 장이면 하나만 틀려도 false
    both = run_checks({1: BEFORE, 2: BEFORE}, {1: SPLIT, 2: later}, {"month": "2027-03"})
    assert both == {"sumSame": True, "lastDaySame": False, "payable": False}
