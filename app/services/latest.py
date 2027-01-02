"""도우미 화면 하나를 그리는 데 필요한 값 모으기 (API-AI-03)."""

from datetime import date
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.clients import try_read
from app.clients.fake import FakeBackend
from app.db.models import Draft, DraftItem, Question, Run
from app.services.cashflow import (
    incomes,
    next_income_date,
    read_cashflow,
    read_dues,
    read_transactions,
    short_contracts,
)
from app.services.memories import load_memories, told_income_date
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
        "balance": None,
        "contracts": [],
    }
    if not view["assistantEnabled"]:
        return view  # 동의 전에는 약속 · 잔액 · 거래내역을 읽지 않는다
    if run := _newest(session, Run, user_id):
        view["run"] = _run(run)
        if run.status == "NEEDS_USER":
            view["question"] = _question(run.questions, user_id, backend, today)
    # 고친 뒤에 보낸 소식이 온 경우 새 것보다 보낸 것을 보여준다
    sent = select(Draft).where(Draft.user_id == user_id, Draft.status == "SENT")
    if draft := session.scalar(sent) or _newest(session, Draft, user_id):
        view["draft"] = _draft(draft)
        view["lastRejection"] = _last_rejection(session, draft)
    view["balance"], view["contracts"] = _money(session, user_id, backend, today)
    if run:
        warnings = run.warnings
        if draft and run.base_draft_id == draft.id:
            # 고치는 중이거나 고치지 못해 이전 요청안이 남았으면 그 요청안의 경고도 이어 보여 준다
            warnings = [*session.get_one(Run, draft.run_id).warnings, *warnings]
        # 이름은 저장하지 않으니 화면을 그릴 때 붙인다
        names = {c["contractId"]: c["lenderName"] for c in view["contracts"]}
        view["run"]["warnings"] = [
            {**w, "lenderName": names.get(w["contractId"])} if "contractId" in w else w
            for w in warnings
        ]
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
    }


def _question(questions: list[Question], user_id: int, backend: FakeBackend, today: date) -> dict:
    *earlier, question = questions
    # 거래내역은 저장하지 않는다. 화면을 그릴 때마다 다시 읽고, 못 읽으면 비워 둔다
    seen = try_read([], read_transactions, backend, user_id, today)
    usual = next_income_date(seen, today)
    return {
        "questionId": question.question_id,
        "topic": question.topic,
        "text": question.text,
        "chips": question.chips,
        "recentIncome": incomes(seen),
        "incomeNote": f"매달 {usual.day}일쯤 월급이 들어왔어요" if usual else None,
        "previousAnswer": earlier[-1].answer if earlier else None,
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


def _last_rejection(session: Session, draft: Draft) -> dict | None:
    if draft.status == "READY":  # 거절 뒤 다시 짠 안이면 거절 이유는 바로 앞의 안에 있다
        contract_ids = [item.contract_id for item in draft.items]
        draft = session.scalar(
            select(Draft)
            .where(
                Draft.user_id == draft.user_id,
                Draft.id < draft.id,
                Draft.status != "DISCARDED",
                Draft.items.any(DraftItem.contract_id.in_(contract_ids)),
            )
            .order_by(Draft.id.desc())
            .limit(1)
        )
    if draft is None or draft.status != "REJECTED":
        return None
    answered = [item for item in draft.items if item.answered_at]
    if not answered:
        return None
    item = max(answered, key=lambda i: i.answered_at)
    return {
        "contractId": item.contract_id,
        "changeId": item.change_id,
        "date": item.answered_at.astimezone(ZoneInfo("Asia/Seoul")).date(),
        "answer": item.answer,
        "reason": item.answer_reason,
    }


def _money(
    session: Session, user_id: int, backend: FakeBackend, today: date
) -> tuple[int | None, list[dict]]:
    """지금 잔액(못 읽었으면 None)과 빌린 약속들의 돈 형편."""
    contracts = backend.borrowed_contracts(user_id)
    if not contracts:
        return None, []
    # 못 읽은 값이 있어도 화면은 읽은 것만으로 그린다
    dues, unread = read_dues(backend, user_id)
    told = told_income_date(load_memories(session, user_id), today)
    cashflow = try_read(None, read_cashflow, backend, user_id, today, told)
    lacking = short_contracts(cashflow, dues, today) if cashflow else {}
    # 한 약속이라도 못 읽었으면 나머지도 모자라지 않다고 말할 수 없다
    unknown = cashflow is None or bool(unread)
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
                # PENDING: 답 기다림, ACCEPTED: 상대가 수락해 두 사람 서명을 기다림
                "pendingChangeStatus": (contract["pendingChange"] or {}).get("status"),
                "shortfall": lacking.get(contract_id),
                # true면 shortfall이 null이어도 괜찮다는 뜻이 아니다
                "shortfallUnknown": unknown and contract_id not in lacking,
            }
        )
    return cashflow and cashflow["balance"], view


def _status_line(first_due: str | None, shortfall: dict | None, today: date) -> str | None:
    if first_due and first_due < today.isoformat():
        return f"연체 {(today - date.fromisoformat(first_due)).days}일"
    if shortfall:
        won = shortfall["lacking"]
        return f"{won // 10000}만원 모자람" if won % 10000 == 0 else f"{won:,}원 모자람"
    return None
