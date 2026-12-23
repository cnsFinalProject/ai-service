"""도우미 화면 하나를 그리는 데 필요한 값 모으기 (API-AI-03)."""

from datetime import date
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.clients.fake import FakeBackend
from app.db.models import Draft, Question, Run
from app.services.cashflow import (
    first_shortfall,
    incomes,
    read_cashflow,
    read_transactions,
    remaining,
)
from app.services.runs import expire_runs
from app.services.settings import get_setting


def can_select(contract: dict) -> bool:
    """변경 요청이 진행 중이거나 변경 3번을 다 쓴 약속은 고를 수 없다."""
    limits = contract["limits"]
    return contract["pendingChange"] is None and limits["changesUsed"] < limits["changesMax"]


def read_latest(session: Session, user_id: int, backend: FakeBackend, today: date) -> dict:
    view = {
        "assistantEnabled": get_setting(session, user_id)["enabled"],
        "run": None,
        "question": None,
        "draft": None,
        "lastRejection": None,
        "contracts": [],
    }
    if not view["assistantEnabled"]:
        return view  # 동의 전에는 약속 · 잔액 · 거래내역을 읽지 않는다
    expire_runs(session, user_id)
    if run := _newest(session, Run, user_id):
        view["run"] = _run(run)
        if run.status == "NEEDS_USER":
            view["question"] = _question(run.questions[-1], user_id, backend, today)
    if draft := _newest(session, Draft, user_id):
        view["draft"] = _draft(draft)
        view["lastRejection"] = _last_rejection(draft)
    view["contracts"] = _contracts(user_id, backend, today)
    return view


def _newest(session: Session, model: type[Run] | type[Draft], user_id: int) -> Run | Draft | None:
    return session.scalar(
        select(model).where(model.user_id == user_id).order_by(model.id.desc()).limit(1)
    )


def _run(run: Run) -> dict:
    return {
        "runId": run.run_id,
        "status": run.status,
        "contractIds": sorted(c.contract_id for c in run.contracts),
        "steps": run.steps,
        "noShortfall": run.no_shortfall,
        "errorCode": run.error_code,
        "startedAt": run.started_at,
        "warnings": run.warnings,
    }


def _question(question: Question, user_id: int, backend: FakeBackend, today: date) -> dict:
    return {
        "questionId": question.question_id,
        "text": question.text,
        "chips": question.chips,
        # 거래내역은 저장하지 않는다. 화면을 그릴 때마다 다시 읽는다
        "recentIncome": incomes(read_transactions(backend, user_id, today)),
    }


def _draft(draft: Draft) -> dict:
    return {
        "draftId": draft.draft_id,
        "status": draft.status,
        "title": draft.title,
        "kind": draft.kind,
        "items": [
            {
                "contractId": item.contract_id,
                "checked": item.chosen,
                "before": item.before,
                "after": item.after,
                "why": item.reason,
                "message": item.message,
            }
            for item in draft.items
        ],
        "options": draft.options,
        "checks": {
            "totalSame": draft.sum_same,
            "lastDateSame": draft.last_day_same,
            "payable": draft.payable,
        },
        "changeRequestsLeft": draft.change_requests_left,
    }


def _last_rejection(draft: Draft) -> dict | None:
    answered = [item for item in draft.items if item.answered_at]
    if draft.status != "REJECTED" or not answered:
        return None
    item = max(answered, key=lambda i: i.answered_at)
    return {
        "contractId": item.contract_id,
        "date": item.answered_at.astimezone(ZoneInfo("Asia/Seoul")).date(),
        "reason": item.answer_reason,
    }


def _contracts(user_id: int, backend: FakeBackend, today: date) -> list[dict]:
    contracts = backend.borrowed_contracts(user_id)
    if not contracts:
        return []
    dues = [
        (row["due"], contract["contractId"], remaining(row))
        for contract in contracts
        for row in backend.remaining_installments(contract["contractId"])
        if remaining(row) > 0
    ]
    amounts = [(due, amount) for due, _, amount in dues]
    shortfall = first_shortfall(read_cashflow(backend, user_id, today), amounts, today)
    lacking = split_shortfall(shortfall, dues, today) if shortfall else {}
    view = []
    for contract in contracts:
        contract_id = contract["contractId"]
        first_due = min((due for due, c, _ in dues if c == contract_id), default=None)
        view.append(
            {
                "contractId": contract_id,
                "lenderName": contract["lenderName"],
                "statusLine": _status_line(first_due, lacking.get(contract_id), today),
                "selectable": can_select(contract),
                "shortfall": lacking.get(contract_id),
            }
        )
    return view


def split_shortfall(
    shortfall: dict, dues: list[tuple[str, int, int]], today: date
) -> dict[int, dict]:
    """모자란 돈을 약속별로 나눈다. 갚는 날이 빠른 회차부터 낸다고 보고 늦은 회차에 먼저 매긴다."""
    this_month = f"{today:%Y-%m}"
    left, result = shortfall["amount"], {}
    in_month = [d for d in dues if max(d[0][:7], this_month) == shortfall["month"]]
    for due, contract_id, amount in sorted(in_month, reverse=True):
        part = min(left, amount)
        if part == 0:
            break
        left -= part
        before = result.get(contract_id, {"lacking": 0})["lacking"]
        result[contract_id] = {"date": due, "lacking": before + part}
    return result


def _status_line(first_due: str | None, shortfall: dict | None, today: date) -> str | None:
    if first_due and first_due < today.isoformat():
        return f"연체 {(today - date.fromisoformat(first_due)).days}일"
    if shortfall:
        won = shortfall["lacking"]
        return f"{won // 10000}만원 모자람" if won % 10000 == 0 else f"{won:,}원 모자람"
    return None
