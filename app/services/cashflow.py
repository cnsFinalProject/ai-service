"""거래내역을 월별 입금 합계로 줄인다. 거래 한 줄씩은 LLM에 보내지 않는다."""

from collections.abc import Iterable
from datetime import date


def last_full_months(today: date, count: int = 3) -> list[str]:
    """이번 달을 뺀 최근 달들, 오래된 것부터 ("2026-11")."""
    this_month = today.year * 12 + today.month - 1
    return [f"{m // 12}-{m % 12 + 1:02d}" for m in range(this_month - count, this_month)]


def monthly_income(transactions: Iterable[dict], months: list[str]) -> dict[str, int]:
    totals = dict.fromkeys(months, 0)
    for t in transactions:
        month = t["date"][:7]
        # 앱 안에서 빌리거나 돌려받은 돈은 다음 달에도 들어올 돈이 아니라서 뺀다
        if t["direction"] == "IN" and not t["isBarobaro"] and month in totals:
            totals[month] += t["amount"]
    return totals
