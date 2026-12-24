"""contract · trade 내부 API를 실제로 부른다. 메서드와 돌려주는 모양은 FakeBackend와 같다."""

import logging

import httpx

from app.clients import BackendError

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 2


class HttpBackend:
    def __init__(
        self,
        contract_url: str,
        trade_url: str,
        token: str,
        transport: httpx.BaseTransport | None = None,
    ):
        options = {
            "headers": {"X-Service-Token": token},
            "timeout": TIMEOUT_SECONDS,
            "transport": transport,
        }
        self._contract = httpx.Client(base_url=contract_url, **options)
        self._trade = httpx.Client(base_url=trade_url, **options)

    def borrowed_contracts(self, user_id: int) -> list[dict]:
        """INT-CTR-03"""
        return _call(self._contract, "GET", f"/internal/users/{user_id}/borrowed-contracts")[
            "items"
        ]

    def validate_change(self, contract_id: int, kind: str, schedule: list[dict]) -> list[str]:
        """INT-CTR-04. 사람이 보낼 때와 같은 규칙으로 보고, 어긋난 점을 돌려준다. 저장하지 않는다."""
        body = {"contractId": contract_id, "type": kind, "newSchedule": schedule}
        result = _call(self._contract, "POST", "/internal/changes/validate", json=body)
        if result["valid"]:
            return []
        # errors 한 줄의 모양이 명세에 없어 문자열로만 바꾼다. 비어 있어도 통과로 보지 않는다
        return [str(e) for e in result.get("errors") or ["contract의 변경 규칙에 맞지 않는다"]]

    def remaining_installments(self, contract_id: int) -> list[dict]:
        """INT-TR-02. 회차 이름 "2-1"을 no 2 · subNo 1로 나눈다."""
        path = f"/internal/contracts/{contract_id}/installments/remaining"
        result = _call(self._trade, "GET", path)
        pending = result.get("pendingRepayment") or {}
        installments = []
        for item in result["items"]:
            no, _, sub_no = item["label"].partition("-")
            in_progress = item["installmentId"] == pending.get("installmentId")
            installments.append(
                {
                    "installmentId": item["installmentId"],
                    "no": int(no),
                    "subNo": int(sub_no or 1),
                    "due": item["dueDate"],
                    "amount": item["amount"],
                    "paidAmount": 0,  # 회차 일부만 갚는 기능이 없다
                    "pendingAmount": pending["amount"] if in_progress else 0,
                    "status": item["status"],
                }
            )
        return installments

    def transactions_page(
        self, user_id: int, start: str, end: str, cursor: str | None = None
    ) -> dict:
        """INT-TR-03"""
        params = {"from": start, "to": end} | ({"cursor": cursor} if cursor else {})
        return _call(self._trade, "GET", f"/internal/users/{user_id}/transactions", params=params)

    def repayment_outlook(self, user_id: int) -> dict:
        """INT-TR-04. 지금은 balance만 쓴다."""
        path = f"/internal/users/{user_id}/repayment-outlook"
        return _call(self._trade, "GET", path, params={"days": 7})


def _call(client: httpx.Client, method: str, path: str, **kwargs) -> dict:
    """실패를 common의 InternalApiErrorDecoder와 같은 규칙으로 BackendError로 바꾼다."""
    try:
        response = client.request(method, path, **kwargs)
    except httpx.TransportError as e:
        logger.warning("내부 API에 닿지 못함: %s", type(e).__name__)
        raise BackendError("UPSTREAM_UNAVAILABLE", retryable=True) from None
    if response.is_success:
        return response.json()
    if response.is_server_error:
        logger.warning("내부 API 실패: %s", response.status_code)
        raise BackendError("UPSTREAM_UNAVAILABLE", retryable=True)
    try:
        code = response.json()["code"]
    except (ValueError, KeyError, TypeError):
        code = "INTERNAL_ERROR"  # 명세의 오류 본문이 아니면 주소나 설정이 틀린 것이다
    # 경로에는 회원 번호가 있어 남기지 않는다
    logger.error("내부 API가 거절함: %s %s", response.status_code, code)
    raise BackendError(code)
