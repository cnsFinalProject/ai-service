"""도우미 켜기 · 끄기(tb_asst_stng_m). 커밋은 부르는 쪽이 한다."""

from sqlalchemy import delete, func, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.db.models import Memory, Rejection, Run, Setting
from app.services.runs import fail


def get_setting(session: Session, user_id: int) -> dict:
    setting = session.scalar(select(Setting).where(Setting.user_id == user_id))
    return {
        "enabled": bool(setting and setting.enabled),
        "consentVersion": setting.consent_version if setting else None,
    }


def require_on(session: Session, user_id: int) -> None:
    """꺼져 있으면 거절한다. 실행 줄을 넣을 때까지 끄기를 기다리게 해, 끈 뒤에 도는 실행이 없게 한다."""
    on = select(Setting.id).where(Setting.user_id == user_id, Setting.enabled)
    if session.scalar(on.with_for_update(read=True)) is None:
        raise AppError("CONSENT_REQUIRED")


def turn_on(session: Session, user_id: int, consent_version: str | None) -> None:
    if consent_version is None:
        raise AppError("CONSENT_REQUIRED")
    values = {"enabled": True, "consent_version": consent_version, "consented_at": func.now()}
    # 처음 켜는 요청 둘이 동시에 와도 한 줄만 남게 한 문장으로 넣거나 고친다
    session.execute(
        insert(Setting)
        .values(user_id=user_id, **values)
        .on_conflict_do_update(
            index_elements=[Setting.user_id],
            set_={
                Setting.enabled: True,
                Setting.consent_version: consent_version,
                Setting.consented_at: func.now(),
                Setting.version: Setting.version + 1,
                Setting.updated_by: f"MBR:{user_id}",
            },
        )
    )


def turn_off(session: Session, user_id: int) -> None:
    """끄고, 돌고 있던 실행을 멈추고, 기억을 지운다. 동의 없이 거래내역을 더 읽지 않게 한다."""
    setting = session.scalar(select(Setting).where(Setting.user_id == user_id).with_for_update())
    if setting is None:
        return
    setting.enabled = False
    setting.version += 1
    active = select(Run).where(Run.user_id == user_id, Run.status.in_(["RUNNING", "NEEDS_USER"]))
    for run in session.scalars(active.with_for_update()):
        fail(session, run, "STOPPED_BY_USER")
    # 실행을 멈춘 뒤에 지운다. 먼저 지우면 그 사이에 온 답이 기억으로 남는다
    session.execute(delete(Memory).where(Memory.user_id == user_id))


def forget_user(session: Session, user_id: int) -> None:
    """탈퇴한 사람의 설정·기억과, 그 사람이 빌리거나 빌려준 쪽인 거절 문장을 지운다."""
    turn_off(session, user_id)
    session.execute(delete(Setting).where(Setting.user_id == user_id))
    mine = or_(Rejection.borrower_id == user_id, Rejection.lender_id == user_id)
    session.execute(delete(Rejection).where(mine))
