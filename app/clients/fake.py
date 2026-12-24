"""contract · trade 내부 API가 생기기 전에 쓰는 가짜 데이터. 응답 모양은 API 명세와 같다."""

from datetime import date

# 가짜 데이터가 2027년 2 · 3월이라 오늘도 고정한다. 내부 API를 붙이면 한국 날짜를 쓴다
TODAY = date(2027, 2, 21)
PAGE_SIZE = 2
# 명세의 ChangeLimits
LIMITS = {
    "changesUsed": 0,
    "changesMax": 3,
    "requestsInCurrent": 0,
    "requestsMax": 3,
    "splitsUsed": 0,
    "splitsMax": 3,
}


class FakeBackend:
    # shortcut: 메모리 속 고정 데이터, SERVICE_TOKEN을 넣으면 HttpBackend를 쓴다
    def __init__(self):
        self.contracts = {
            7: [
                {
                    "contractId": 1,
                    "lenderId": 21,
                    "lenderName": "김*수",
                    "pendingChange": None,
                    "limits": dict(LIMITS),
                    "rejections": [],
                }
            ],
            8: [],
        }
        self.installments = {
            1: [
                _installment(12, 2, "2027-02-28", 100000),
                _installment(13, 3, "2027-03-31", 100000),
            ],
            2: [_installment(21, 1, "2027-02-28", 500000)],
        }
        self.balance = {7: 70000, 8: 0}
        self.transactions = {
            7: [
                _transaction("2026-11-05", 200000),
                _transaction("2026-11-20", 30000, direction="OUT"),
                _transaction("2026-12-05", 210000),
                _transaction("2026-12-10", 300000, is_barobaro=True),
                _transaction("2027-01-05", 190000),
                _transaction("2027-02-01", 50000),
            ],
            8: [],
        }

    def borrowed_contracts(self, user_id: int) -> list[dict]:
        """INT-CTR-03"""
        return self.contracts.get(user_id, [])

    def validate_change(self, contract_id: int, kind: str, schedule: list[dict]) -> list[str]:
        """INT-CTR-04"""
        return []

    def remaining_installments(self, contract_id: int) -> list[dict]:
        """INT-TR-02"""
        return self.installments[contract_id]

    def repayment_outlook(self, user_id: int) -> dict:
        """INT-TR-04"""
        return {"items": [], "balance": self.balance[user_id]}

    def transactions_page(
        self, user_id: int, start: str, end: str, cursor: str | None = None
    ) -> dict:
        """INT-TR-03. start · end 날짜를 모두 포함한다."""
        rows = [t for t in self.transactions[user_id] if start <= t["date"] <= end]
        offset = int(cursor or 0)
        after = offset + PAGE_SIZE
        return {
            "items": rows[offset:after],
            "nextCursor": str(after) if after < len(rows) else None,
        }


def _installment(installment_id: int, no: int, due: str, amount: int) -> dict:
    return {
        "installmentId": installment_id,
        "no": no,
        "subNo": 1,
        "due": due,
        "amount": amount,
        "paidAmount": 0,
        "pendingAmount": 0,
        "status": "SCHEDULED",
    }


def _transaction(date: str, amount: int, direction: str = "IN", is_barobaro: bool = False) -> dict:
    return {"date": date, "amount": amount, "direction": direction, "isBarobaro": is_barobaro}
