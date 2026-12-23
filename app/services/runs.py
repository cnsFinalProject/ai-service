"""실행 기록(tb_asst_excn_t)의 시작 · 진행 · 끝. 커밋은 부르는 쪽이 한다."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Draft, OutboxEvent, Run, RunContract

RUN_SECONDS = 60
STEPS = [
    "약속 읽기",
    "남은 회차·변경 요청 횟수 보기",
    "최근 3달 들어온 돈 보기",
    "일정 다시 계산",
    "요청안 정리",
]


class RunError(Exception):
    """실행을 시작할 수 없다. code는 API 오류 코드와 같다."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def find_same_request(
    session: Session, user_id: int, key: UUID, contract_ids: set[int]
) -> Run | None:
    """같은 Idempotency-Key로 이미 시작한 실행. 내용이 다르면 거절한다."""
    run = session.scalar(select(Run).where(Run.user_id == user_id, Run.idempotency_key == key))
    if run and (run.kind != "CREATE" or {c.contract_id for c in run.contracts} != contract_ids):
        raise RunError("IDEMPOTENCY_KEY_REUSED")
    return run


def start_run(
    session: Session, user_id: int, key: UUID, contract_ids: set[int], no_shortfall: bool
) -> Run:
    """실행 한 줄과 체크한 약속을 넣는다. 모자람이 없으면 LLM 없이 바로 끝난 실행이 된다."""
    expire_runs(session, user_id)
    run = Run(
        user_id=user_id,
        kind="CREATE",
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
            raise RunError("RUN_IN_PROGRESS") from e
        if constraint == "uk_asst_excn_mbr_sn_idem_key":
            # 같은 요청 둘이 거의 동시에 왔다. 먼저 들어간 쪽만 루프를 돌린다
            raise RunError("REQUEST_IN_PROGRESS") from e
        raise
    return run


def lock_running(session: Session, run_id: int) -> Run | None:
    """아직 RUNNING인 실행을 잠근다. 그만두기나 시간 초과로 이미 끝났으면 None."""
    return session.scalar(
        select(Run).where(Run.id == run_id, Run.status == "RUNNING").with_for_update()
    )


def succeed(session: Session, run: Run, draft: Draft) -> None:
    run.status = "SUCCEEDED"
    run.ended_at = datetime.now(UTC)
    run.draft = draft
    _signal(session, run.user_id, "ASSISTANT_DRAFT_READY")


def fail(session: Session, run: Run, error_code: str) -> None:
    run.status = "FAILED"
    run.error_code = error_code
    run.ended_at = datetime.now(UTC)
    if error_code != "STOPPED_BY_USER":
        _signal(session, run.user_id, "ASSISTANT_DRAFT_FAILED")


def expire_runs(session: Session, user_id: int) -> None:
    """60초가 지난 실행을 TIMEOUT으로 끝낸다. 서버가 죽어 남은 줄이 다음 실행을 막지 않게 한다."""
    limit = datetime.now(UTC) - timedelta(seconds=RUN_SECONDS)
    overdue = (
        select(Run)
        .where(Run.user_id == user_id, Run.status == "RUNNING", Run.started_at < limit)
        .with_for_update()
    )
    for run in session.scalars(overdue):
        fail(session, run, "TIMEOUT")
    session.flush()


def _signal(session: Session, user_id: int, event_type: str) -> None:
    # 요청안은 약속 여러 개에 걸쳐서 contractId · version이 없다
    payload = {
        "type": event_type,
        "contractId": None,
        "version": None,
        "targetUserIds": [user_id],
    }
    session.add(OutboxEvent(aggregate_id=user_id, topic="signal", payload=payload))
