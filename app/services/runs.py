"""실행 기록(tb_asst_excn_t)의 시작 · 진행 · 끝. 커밋은 부르는 쪽이 한다."""

import re
from datetime import UTC, date, datetime, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.clients import BackendError
from app.clients.fake import FakeBackend
from app.core.errors import AppError
from app.db.models import Draft, DraftItem, Run, RunContract
from app.services.cashflow import read_dues
from app.services.signals import add_signal

RUN_SECONDS = 60
ANSWER_HOURS = 24
# 직접 쓴 답에 섞인 계좌번호 · 전화번호 · 주민번호. LLM에 보내지도 저장하지도 않는다. 날짜는 8자리다
LONG_NUMBER = re.compile(r"\d(?:(?:[ -]{0,3}|[._·]|(?<=\d\d)\)[ -]?)\d){9,}")
# 날짜 옆 금액까지 가리지 않게 먼저 떼어 낸다
DATE = re.compile(r"((?<![\d.-])(?:20\d\d-\d\d-\d\d|(?:20\d\d\.)?\d{1,2}\.\d{1,2})(?![\d-]|\.\d))")
STEPS = [
    "약속 읽기",
    "남은 회차와 변경 요청 횟수 보기",
    "최근 3달 들어온 돈 보기",
    "일정 다시 계산",
    "요청안 정리",
]


def find_same_request(
    session: Session,
    user_id: int,
    key: UUID,
    contract_ids: set[int],
    base_draft_id: int | None = None,
    revise_text: str | None = None,
) -> Run | None:
    """같은 Idempotency-Key로 이미 시작한 실행. 내용이 다르면 거절한다."""
    run = session.scalar(select(Run).where(Run.user_id == user_id, Run.idempotency_key == key))
    asked = (base_draft_id, revise_text, contract_ids)
    if (
        run
        and (run.base_draft_id, run.revise_text, {c.contract_id for c in run.contracts}) != asked
    ):
        raise AppError("IDEMPOTENCY_KEY_REUSED")
    return run


def start_run(
    session: Session,
    user_id: int,
    key: UUID,
    contract_ids: set[int],
    no_shortfall: bool,
    backend: FakeBackend,
    today: date,
    base_draft_id: int | None = None,
    revise_text: str | None = None,
) -> Run:
    """실행 한 줄과 체크한 약속을 넣는다. 모자람이 없으면 LLM 없이 바로 끝난 실행이 된다."""
    expire_runs(session, user_id, backend, today)
    if _has_sent_draft(session, user_id):
        # TODO(결정필요): 보낸 요청안이 있을 때의 오류 코드. 지금은 상태 오류로 알린다
        raise AppError("INVALID_STATE", status="SENT")
    run = Run(
        user_id=user_id,
        kind="REVISE" if base_draft_id else "CREATE",
        base_draft_id=base_draft_id,
        revise_text=revise_text,
        idempotency_key=key,
        status="SUCCEEDED" if no_shortfall else "RUNNING",
        no_shortfall=no_shortfall,
        ended_at=datetime.now(UTC) if no_shortfall else None,
        steps=[{"name": name, "done": False} for name in STEPS],
        contracts=[RunContract(contract_id=c) for c in sorted(contract_ids)],
    )
    try:
        with session.begin_nested():
            session.add(run)
    except IntegrityError as e:
        constraint = e.orig.diag.constraint_name
        if constraint == "uq_asst_excn_mbr_sn_actvtn":
            raise AppError("RUN_IN_PROGRESS") from e
        if constraint == "uk_asst_excn_mbr_sn_idem_key":
            # 같은 요청 둘이 거의 동시에 왔다. 먼저 들어간 쪽만 루프를 돌린다
            raise AppError("REQUEST_IN_PROGRESS") from e
        raise
    return run


def lock_running(session: Session, run_id: int) -> Run | None:
    """아직 RUNNING인 실행을 잠근다. 그만두기나 시간 초과로 이미 끝났으면 None."""
    return session.scalar(
        select(Run).where(Run.id == run_id, Run.status == "RUNNING").with_for_update()
    )


def working_since(run: Run) -> datetime:
    """60초를 재기 시작하는 때. 사용자가 답을 고르는 동안은 세지 않는다."""
    return run.questions[-1].answered_at if run.questions else run.started_at


def mask(value: str) -> str:
    """계좌번호처럼 긴 번호는 저장하지도 LLM에 보내지도 않는다."""
    return "".join(
        part if DATE.fullmatch(part) else LONG_NUMBER.sub("***", part) for part in DATE.split(value)
    )


def last_reasons(session: Session, user_id: int, chosen: set[int]) -> list[str]:
    """고른 약속으로 마지막에 보낸 요청안이 거절됐으면 그 이유들."""
    draft = session.scalar(
        select(Draft)
        .where(
            Draft.user_id == user_id,
            Draft.status.not_in(["READY", "DISCARDED"]),
            Draft.items.any(DraftItem.contract_id.in_(chosen)),
        )
        .order_by(Draft.id.desc())
        .limit(1)
    )
    if draft is None or draft.status != "REJECTED":
        return []
    # 가리지 않고 저장한 옛 이유가 있을 수 있다
    return [mask(item.answer_reason) for item in draft.items if item.answer_reason]


def answer_question(run: Run, question_id: UUID, value: str, remember: bool) -> str:
    """기다리던 질문에 답을 남기고 다시 RUNNING으로 바꾼다. 루프에 넘길 답을 돌려준다."""
    if run.status != "NEEDS_USER" or run.questions[-1].question_id != question_id:
        raise AppError("INVALID_STATE", status=run.status)
    question = run.questions[-1]
    question.answer = mask(value)
    question.remember = remember
    question.answered_at = datetime.now(UTC)
    run.status = "RUNNING"
    return question.answer


def _has_sent_draft(session: Session, user_id: int) -> bool:
    sent = select(Draft.id).where(Draft.user_id == user_id, Draft.status == "SENT")
    return session.scalar(sent) is not None


def succeed(session: Session, run: Run, draft: Draft) -> None:
    if _has_sent_draft(session, run.user_id):
        # 실행하는 동안 이전 요청안을 보냈다. 새 요청안을 남기면 보낸 요청이 가려진다
        return fail(session, run, "STOPPED_BY_USER")
    _end(session, run, "SUCCEEDED")
    run.draft = draft
    if run.base_draft_id:
        # 새 요청안이 나온 뒤에만 이전 것을 버린다. 고치다 실패하면 이전 것이 그대로 남는다
        base = session.get(Draft, run.base_draft_id, with_for_update=True, populate_existing=True)
        if base.status == "READY":
            discard(base)
    add_signal(session, run.user_id, "ASSISTANT_DRAFT_READY", run.run_id)


def decline(session: Session, run: Run) -> None:
    """감액처럼 들어줄 수 없는 부탁. 이전 요청안은 그대로 두고 앱이 안내 문구를 띄운다."""
    base_run = session.get_one(Run, session.get_one(Draft, run.base_draft_id).run_id)
    # 화면에 남는 것은 이전 요청안이라 그 요청안의 경고도 이어 보여 준다
    run.warnings = [*base_run.warnings, {"code": "REVISE_DECLINED"}]
    _end(session, run, "SUCCEEDED")


def discard(draft: Draft) -> None:
    """요청안을 버린다. 보내기 전이라 계약은 바뀌지 않는다."""
    draft.status, draft.ended_at = "DISCARDED", func.now()


def fail(session: Session, run: Run, error_code: str) -> None:
    _end(session, run, "FAILED")
    run.error_code = error_code
    if error_code != "STOPPED_BY_USER":
        add_signal(session, run.user_id, "ASSISTANT_DRAFT_FAILED", run.run_id)


def _end(session: Session, run: Run, status: str) -> None:
    """루프 상태에는 거래내역이 섞여 있어, 실행이 끝나면 같은 트랜잭션에서 지운다."""
    run.status = status
    run.ended_at = datetime.now(UTC)
    connection = session.connection().connection.driver_connection
    PostgresSaver(connection).delete_thread(str(run.run_id))


def expire_runs(session: Session, user_id: int, backend: FakeBackend, today: date) -> None:
    """60초가 지난 실행과 답이 오지 않는 실행을 TIMEOUT으로 끝낸다. 남은 줄이 다음 실행을 막지 않게 한다."""
    limit = datetime.now(UTC) - timedelta(seconds=RUN_SECONDS)
    active = (
        select(Run)
        .where(Run.user_id == user_id, Run.status.in_(("RUNNING", "NEEDS_USER")))
        .with_for_update()
    )
    for run in session.scalars(active):
        if run.status == "NEEDS_USER":
            if _answer_is_late(run, backend, today):
                # 답하지 않은 사람에게 실패 알림까지 보내지는 않는다
                _end(session, run, "FAILED")
                run.error_code = "TIMEOUT"
        elif working_since(run) < limit:
            fail(session, run, "TIMEOUT")
    session.flush()


def _answer_is_late(run: Run, backend: FakeBackend, today: date) -> bool:
    """24시간 동안 답이 없거나, 기다리는 사이에 체크한 약속의 갚는 날이 지났다."""
    asked_at = run.questions[-1].asked_at
    if datetime.now(UTC) - asked_at >= timedelta(hours=ANSWER_HOURS):
        return True
    asked = asked_at.astimezone(ZoneInfo("Asia/Seoul")).date()
    if asked >= today:
        return False
    mine = {contract.contract_id for contract in run.contracts}
    try:
        dues, _ = read_dues(backend, run.user_id)
    except BackendError:  # 못 읽으면 24시간만 본다
        return False
    return any(cid in mine and str(asked) <= due < str(today) for due, cid, _ in dues)
