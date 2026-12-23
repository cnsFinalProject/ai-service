"""거래내역을 월별 입금 합계로 줄이고, 갚을 돈이 처음 모자라는 달을 찾는다. LLM을 부르지 않는다."""

from calendar import monthrange
from collections import Counter
from collections.abc import Iterable
from datetime import date

from app.clients.fake import FakeBackend


def last_full_months(today: date, count: int = 3) -> list[str]:
    """이번 달을 뺀 최근 달들, 오래된 것부터 ("2026-11")."""
    this_month = today.year * 12 + today.month - 1
    return [f"{m // 12}-{m % 12 + 1:02d}" for m in range(this_month - count, this_month)]


def read_transactions(backend: FakeBackend, user_id: int, today: date) -> list[dict]:
    """최근 온전한 3달의 첫날부터 오늘까지의 거래. LLM에 보내거나 저장하지 않는다."""
    transactions, cursor = [], None
    while True:
        page = backend.transactions_page(
            user_id, f"{last_full_months(today)[0]}-01", today.isoformat(), cursor
        )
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


def next_income_date(transactions: Iterable[dict], today: date) -> date | None:
    """가장 컸던 입금과 같은 날짜로 오늘 뒤에 처음 오는 날. 질문의 보기로만 쓴다."""
    biggest = max(incomes(transactions), key=lambda i: (i["amount"], i["date"]), default=None)
    if biggest is None:
        return None
    day = date.fromisoformat(biggest["date"]).day
    year, month = today.year, today.month
    while True:
        # 31일 입금은 30일까지인 달이면 30일로 본다
        candidate = date(year, month, min(day, monthrange(year, month)[1]))
        if candidate > today:
            return candidate
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def read_cashflow(backend: FakeBackend, user_id: int, today: date) -> dict:
    """지금 잔액과 최근 3달의 월별 입금 합계. 거래 한 줄씩은 여기서 버린다."""
    transactions = read_transactions(backend, user_id, today)
    return {
        "balance": backend.repayment_outlook(user_id)["balance"],
        "monthlyIn": monthly_income(transactions, last_full_months(today)),
    }


def remaining(installment: dict) -> int:
    """회차 하나의 남은 돈. 송금 처리 중인 돈(pendingAmount)은 이미 낸 것으로 본다."""
    return installment["amount"] - installment["paidAmount"] - installment["pendingAmount"]


def find_shortfall(
    backend: FakeBackend, user_id: int, today: date, changed: dict[int, list[dict]] | None = None
) -> dict | None:
    """빌린 약속을 모두 합쳐 처음 모자라는 달과 금액. None이면 모자람이 없어 LLM을 부르지 않는다.

    changed를 주면 그 약속만 바꾼 일정({no, due, amount} 줄)으로 계산한다.
    """
    dues = []
    for contract_id in (c["contractId"] for c in backend.borrowed_contracts(user_id)):
        if changed and contract_id in changed:
            dues += [(row["due"], row["amount"]) for row in changed[contract_id]]
        else:
            items = backend.remaining_installments(contract_id)
            dues += [(i["due"], remaining(i)) for i in items]
    return first_shortfall(read_cashflow(backend, user_id, today), dues, today)


def first_shortfall(cashflow: dict, dues: Iterable[tuple[str, int]], today: date) -> dict | None:
    # shortcut: 달 단위로만 본다. 같은 달 안에서 갚는 날이 입금일보다 빠른 경우는 못 잡는다,
    # 날짜별 예상 입금이 정해지면 일 단위로 바꾼다
    this_month = f"{today:%Y-%m}"
    owed = Counter()
    for due, amount in dues:
        owed[max(due[:7], this_month)] += amount  # 연체된 회차는 이번 달에 낼 돈이다
    paid = 0
    for month in sorted(owed):
        paid += owed[month]
        left = _balance_in(cashflow, month, today) - paid
        if left < 0:
            return {"month": month, "amount": -left}
    return None


def check_due_date(backend: FakeBackend, user_id: int, due: str, today: date) -> tuple[int, int]:
    """그날 갚을 돈 합계와, 그 전 회차를 모두 낸 뒤의 예상 잔액."""
    dues = [
        (row["due"], remaining(row))
        for contract in backend.borrowed_contracts(user_id)
        for row in backend.remaining_installments(contract["contractId"])
    ]
    needed = sum(amount for day, amount in dues if day == due)
    earlier = sum(amount for day, amount in dues if day < due)
    cashflow = read_cashflow(backend, user_id, today)
    return needed, _balance_in(cashflow, due[:7], today) - earlier


def _balance_in(cashflow: dict, month: str, today: date) -> int:
    """아무것도 갚지 않았을 때 그 달의 예상 잔액."""
    # 다음 달부터 최근 3달 평균만큼 들어온다고 본다. 이번 달 입금은 이미 잔액에 있어 더하지 않는다
    income = sum(cashflow["monthlyIn"].values()) // len(cashflow["monthlyIn"])
    months_ahead = (int(month[:4]) - today.year) * 12 + int(month[5:]) - today.month
    return cashflow["balance"] + income * months_ahead
