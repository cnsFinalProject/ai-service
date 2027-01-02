"""거래내역을 월별 입금 합계로 줄이고, 갚을 돈이 처음 모자라는 달을 찾는다. LLM을 부르지 않는다."""

from calendar import monthrange
from collections import Counter
from collections.abc import Iterable
from datetime import date, timedelta
from itertools import groupby

from app.clients import try_read
from app.clients.fake import FakeBackend

# 매달 들어오는 같은 돈으로 볼 차이. 기획에 없어 우리가 정한 값이다
SAME_DAYS = 3
SAME_AMOUNT_PERCENT = 20


def last_full_months(today: date, count: int = 3) -> list[str]:
    """이번 달을 뺀 최근 달들, 오래된 것부터 ("2026-11")."""
    this_month = today.year * 12 + today.month - 1
    return [f"{m // 12}-{m % 12 + 1:02d}" for m in range(this_month - count, this_month)]


def read_transactions(backend: FakeBackend, user_id: int, today: date) -> list[dict]:
    """최근 온전한 3달의 첫날부터 오늘까지의 거래. LLM에 보내거나 저장하지 않는다."""
    # 1일에 받을 돈을 전달 말에 당겨 받은 것도 보이게 며칠 먼저부터 읽는다
    start = date.fromisoformat(f"{last_full_months(today)[0]}-01") - timedelta(days=SAME_DAYS)
    transactions, cursor = [], None
    while True:
        page = backend.transactions_page(user_id, start.isoformat(), today.isoformat(), cursor)
        transactions += page["items"]
        cursor = page["nextCursor"]
        if cursor is None:
            return transactions


def incomes(transactions: Iterable[dict]) -> list[dict]:
    """들어온 돈의 날짜와 금액만."""
    return [
        {"date": t["date"], "amount": t["amount"]}
        for t in transactions
        # 앱 안에서 빌리거나 돌려받은 돈은 다음 달에도 들어올 돈이 아니라서 뺀다
        if t["direction"] == "IN" and not t["isBarobaro"]
    ]


def monthly_income(transactions: Iterable[dict], months: list[str]) -> dict[str, int]:
    totals = dict.fromkeys(months, 0)
    for income in incomes(transactions):
        if (month := income["date"][:7]) in totals:
            totals[month] += income["amount"]
    return totals


def _monthly_income(transactions: Iterable[dict], today: date) -> tuple[int, int] | None:
    """매달 돈이 들어오는 날짜(1~31)와 금액. 31은 말일이다.

    최근 3달 동안 달마다 비슷한 날에 비슷한 금액이 들어온 돈만 본다. 한 번 크게 들어온 돈은 쓰지 않는다.
    """
    # shortcut: 매주 들어오는 돈도 매달 들어온 것으로 볼 수 있다, 사용자에게 날짜를 확인받지 않게 되면 고친다
    rows = [(date.fromisoformat(i["date"]), i["amount"]) for i in incomes(transactions)]
    months = last_full_months(today)
    # 1일에 받을 돈을 당겨 받으면 지난달에는 그 돈이 없을 수 있어 세 달에서 모두 찾는다
    candidates = [(amount, day) for day, amount in rows if f"{day:%Y-%m}" in months]
    for usual_amount, usual in sorted(candidates, reverse=True):
        found = [
            next((r for r in rows if _is_same_income(*r, month, usual.day, usual_amount)), None)
            for month in months
        ]
        # 비슷한 금액인지는 가장 최근 달에 받은 돈과 견준다
        if all(found) and all(
            _is_same_income(*row, month, usual.day, found[-1][1])
            for row, month in zip(found, months, strict=True)
        ):
            break
    else:
        return None
    # 주말이라 당겨 받았거나 2월 말일에 받은 달이 있어도 원래 날짜가 남게 가운데 값을 쓴다
    days = sorted(day.day for day, _ in found)
    # 31일에 받은 달이 있으면 말일이다. 다만 1일에 받을 돈을 12/31에 당겨 받은 것은 말일이 아니다
    return (31 if days[-1] == 31 and days[1] >= 29 else days[1]), found[-1][1]


def next_income_date(transactions: Iterable[dict], today: date) -> date | None:
    """매달 들어오는 돈이 오늘 뒤에 처음 올 날. 어림한 날이다."""
    transactions = list(transactions)
    monthly = _monthly_income(transactions, today)
    if monthly is None:
        return None
    usual, amount = monthly
    rows = [(date.fromisoformat(i["date"]), i["amount"]) for i in incomes(transactions)]
    expected = _day_of(f"{today:%Y-%m}", usual)
    # 미리 당겨 받은 돈은 이미 잔액에 있으니 그다음 달 것을 찾는다
    while expected <= today or any(
        _is_same_income(d, a, f"{expected:%Y-%m}", usual, amount) for d, a in rows
    ):
        expected = _day_of(f"{expected.replace(day=1) + timedelta(days=31):%Y-%m}", usual)
    return expected


def _is_same_income(day: date, amount: int, month: str, usual_day: int, usual_amount: int) -> bool:
    return (
        abs((day - _day_of(month, usual_day)).days) <= SAME_DAYS
        and abs(amount - usual_amount) * 100 <= usual_amount * SAME_AMOUNT_PERCENT
    )


def _day_of(month: str, day: int) -> date:
    """그 달의 그 날짜. 31일은 30일까지인 달이면 30일로 본다."""
    year, number = int(month[:4]), int(month[5:])
    return date(year, number, min(day, monthrange(year, number)[1]))


def _late_income_date(transactions: list[dict], today: date) -> date | None:
    """입금일을 못 찾았을 때 늦게 잡는 날. 이번 달 몫이 이미 들어왔으면 다음 달 말일로 본다."""
    monthly = monthly_income(transactions, last_full_months(today))
    if not any(monthly.values()):
        return None
    this_month = f"{today:%Y-%m}"
    end = _day_of(this_month, 31)
    received = monthly_income(transactions, [this_month])[this_month]
    if today < end and received < min(monthly.values()):
        return end
    return _day_of(f"{end + timedelta(days=1):%Y-%m}", 31)


def read_cashflow(
    backend: FakeBackend,
    user_id: int,
    today: date,
    told_income: date | None = None,
    income_required: bool = True,
    assume_late_income: bool = False,
) -> dict:
    """지금 잔액, 최근 3달의 월별 입금 합계, 다음 입금 예상일. 거래 한 줄씩은 여기서 버린다.

    told_income은 사용자가 알려 준 입금일이고, 있으면 어림한 날보다 먼저다.
    assume_late_income이 True면 입금일을 못 찾았을 때 늦게 잡은 날에 들어온다고 본다. 사용자에게 물어보는
    도우미 실행에서만 쓴다. 알림이나 첫 확인에서 쓰면 확인 안 된 돈 때문에 모자람을 놓친다.
    income_required가 False면 거래를 못 읽어도 입금 0으로 돌려준다. 잔액은 늘 읽어야 한다.
    """
    if income_required:
        transactions = read_transactions(backend, user_id, today)
    else:
        transactions = try_read([], read_transactions, backend, user_id, today)
    guess = next_income_date(transactions, today)
    monthly = _monthly_income(transactions, today)
    expected = told_income or guess
    late = None
    if assume_late_income and not expected:
        late = _late_income_date(transactions, today)
    this_month = f"{today:%Y-%m}"
    return {
        "balance": backend.repayment_outlook(user_id)["balance"],
        "monthlyIn": monthly_income(transactions, last_full_months(today)),
        "nextIncomeDate": expected and expected.isoformat(),
        "lateIncomeDate": late and late.isoformat(),
        # 30일 입금도 2월에는 2/28이라, 3월에 30일인지 말일인지 알려면 원래 날짜가 있어야 한다
        "incomeDay": monthly[0] if monthly and expected == guess else None,
        "incomeAmount": monthly[1] if monthly else None,
        "receivedThisMonth": monthly_income(transactions, [this_month])[this_month],
    }


def remaining(installment: dict) -> int:
    """회차 하나의 남은 돈. 송금 처리 중인 돈(pendingAmount)은 이미 낸 것으로 본다."""
    return installment["amount"] - installment["paidAmount"] - installment["pendingAmount"]


def read_dues(
    backend: FakeBackend, user_id: int, changed: dict[int, list[dict]] | None = None
) -> tuple[list[tuple[str, int, int]], list[int]]:
    """빌린 약속 모두의 낼 돈 (갚는 날, 약속, 금액)과, 회차를 못 읽어 빠진 약속들.

    changed를 주면 그 약속만 바꾼 일정({no, due, amount} 줄)으로 넣는다.
    """
    dues, unread = [], []
    for cid in (c["contractId"] for c in backend.borrowed_contracts(user_id)):
        if changed and cid in changed:
            dues += [(row["due"], cid, row["amount"]) for row in changed[cid]]
            continue
        items = try_read(None, backend.remaining_installments, cid)
        if items is None:
            unread.append(cid)
        else:
            dues += [(i["due"], cid, remaining(i)) for i in items if remaining(i) > 0]
    return dues, unread


def first_shortfall(
    cashflow: dict, dues: Iterable[tuple[str, int, int]], today: date
) -> dict | None:
    """처음 모자라는 달과 금액. None이면 모자람이 없어 LLM을 부르지 않는다."""
    owed = Counter()
    for due, _, amount in dues:
        owed[max(due, today.isoformat())] += amount  # 연체된 회차는 오늘 낼 돈이다
    paid, first = 0, None
    for due in sorted(owed):
        if first and due[:7] != first["month"]:
            break
        paid += owed[due]
        lacking = paid - _balance_on(cashflow, due, today)
        # 같은 달에 갚는 날이 여럿이면 가장 많이 모자라는 날의 금액을 쓴다
        if lacking > (first["amount"] if first else 0):
            first = {"month": due[:7], "amount": lacking}
    return first


def short_contracts(
    cashflow: dict, dues: Iterable[tuple[str, int, int]], today: date
) -> dict[int, dict]:
    """약속별로 처음 모자라는 갚는 날. 갚는 날이 빠른 회차부터 낸다고 본다.

    needed는 그날 갚을 돈 모두, balance는 앞 회차를 내고 그날 남아 있을 돈, lacking은 이 약속 몫이다.
    """
    dues = sorted(dues)
    first = first_shortfall(cashflow, dues, today)
    if first is None:
        return {}
    # 7일 전 알림을 받은 회차는 다음 달이어도 표시한다
    until = max(f"{first['month']}-31", (today + timedelta(days=7)).isoformat())
    earlier, result = 0, {}
    for due, same_day in groupby(dues, key=lambda d: d[0]):
        if due > until:
            break
        amounts = Counter()  # 한 약속의 회차 두 개가 같은 날일 수 있어 약속별로 더한다
        for _, contract_id, amount in same_day:
            amounts[contract_id] += amount
        needed = amounts.total()
        balance = max(_balance_on(cashflow, due, today) - earlier, 0)
        left = needed - balance
        for contract_id, amount in reversed(amounts.items()):
            if (part := min(left, amount)) <= 0:
                break
            left -= part
            row = {"date": due, "needed": needed, "balance": balance, "lacking": part}
            result.setdefault(contract_id, row)
        earlier += needed
    return result


def can_postpone(
    cashflow: dict, dues: list[tuple[str, int, int]], movable: set[int], today: date
) -> bool:
    """처음 모자라는 날까지 낼 돈 중에 그 뒤로 미룰 수 있는 회차가 있는가. 모자람이 있을 때만 부른다.

    마지막 갚는 날은 못 바꾸니, 마지막 회차나 한 번에 갚는 약속뿐이면 어떻게 나눠도 그날 모자란다.
    """
    now = today.isoformat()
    day = max(min(s["date"] for s in short_contracts(cashflow, dues, today).values()), now)
    last = {}
    for due, contract_id, _ in sorted(dues):
        last[contract_id] = due
    return any(c in movable and max(due, now) <= day < last[c] for due, c, _ in dues)


def check_due_date(
    backend: FakeBackend, user_id: int, due: str, today: date, told_income: date | None = None
) -> tuple[int, int]:
    """그날 갚을 돈 합계와, 그 전 회차를 모두 낸 뒤의 예상 잔액."""
    dues = [
        (row["due"], remaining(row))
        for contract in backend.borrowed_contracts(user_id)
        for row in backend.remaining_installments(contract["contractId"])
    ]
    needed = sum(amount for day, amount in dues if day == due)
    earlier = sum(amount for day, amount in dues if day < due)
    cashflow = read_cashflow(backend, user_id, today, told_income)
    return needed, _balance_on(cashflow, due, today) - earlier


def _balance_on(cashflow: dict, due: str, today: date) -> int:
    """아무것도 갚지 않았을 때 그날의 예상 잔액. 그날 들어올 돈까지 더한다."""
    # shortcut: 한 달 입금이 모두 다음 입금일과 같은 날짜에 들어온다고 본다,
    # 월급이 두 번으로 나뉘는 사람이 많으면 입금마다 날짜를 따로 어림한다
    day = max(date.fromisoformat(due), today)
    known = cashflow.get("nextIncomeDate")
    payday = date.fromisoformat(known or cashflow.get("lateIncomeDate") or date.max.isoformat())
    if day < payday:
        return cashflow["balance"]
    # 원래 날짜를 모르면, 그달의 말일에 들어올 돈은 다음 달에도 말일로 본다 (2/28 다음은 3/31)
    is_month_end = payday.day == monthrange(payday.year, payday.month)[1]
    usual = cashflow.get("incomeDay") or (31 if is_month_end else payday.day)
    arrived = day >= _day_of(f"{day:%Y-%m}", usual)
    times = (day.year - payday.year) * 12 + day.month - payday.month + arrived
    # 매달 받는 돈을 찾았으면 그 돈만 센다. 평균에는 한 번 크게 들어온 돈도 섞인다
    income = cashflow.get("incomeAmount") or (
        sum(cashflow["monthlyIn"].values()) // len(cashflow["monthlyIn"])
    )
    if not known:
        income = min(cashflow["monthlyIn"].values())  # 날짜도 모르니 가장 적게 들어온 달만큼만 센다
        if f"{payday:%Y-%m}" == f"{today:%Y-%m}":  # 이번 달에 이미 받은 돈은 잔액에 들어 있다
            return cashflow["balance"] + income * times - cashflow.get("receivedThisMonth", 0)
    return cashflow["balance"] + income * times
