"""infra 레포의 10_ai_db_postgres.sql에 맞춘 모델. 표는 그 DDL이 만들고 여기서는 만들지 않는다."""

import uuid
from contextvars import ContextVar
from datetime import date, datetime
from typing import ClassVar

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, DateTime, FetchedValue, ForeignKey, SmallInteger
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# 지금 일을 시킨 회원. 받은 이벤트 처리와 outbox 보내기처럼 회원이 시키지 않은 일에서는 비어 있다
acting_user: ContextVar[int | None] = ContextVar("acting_user", default=None)


def _author() -> str:
    user_id = acting_user.get()
    return "SVC:ai-service" if user_id is None else f"MBR:{user_id}"


class Base(DeclarativeBase):
    type_annotation_map: ClassVar = {
        int: BigInteger,
        datetime: DateTime(timezone=True),
        dict: JSONB,
        list: JSONB,
    }

    created_by: Mapped[str] = mapped_column("frst_rgtr_id", default=_author)
    # on_conflict_do_update에는 onupdate가 걸리지 않아 set_에 직접 적는다
    updated_by: Mapped[str] = mapped_column("last_mdfr_id", default=_author, onupdate=_author)


def db_default(name: str, *args):
    """값을 넣지 않으면 DDL의 DEFAULT를 쓰는 칸."""
    return mapped_column(name, *args, server_default=FetchedValue())


class Setting(Base):
    """도우미 설정. 회원당 한 줄이고, 줄이 없으면 꺼짐이다."""

    __tablename__ = "tb_asst_stng_m"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    user_id: Mapped[int] = mapped_column("mbr_sn")
    enabled: Mapped[bool] = mapped_column("use_yn")
    consent_version: Mapped[str | None] = mapped_column("agre_ver")
    consented_at: Mapped[datetime | None] = mapped_column("agre_dt")
    version: Mapped[int] = db_default("ver")


class Run(Base):
    """도우미 실행 한 번."""

    __tablename__ = "tb_asst_excn_t"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    run_id: Mapped[uuid.UUID] = db_default("rls_id")
    user_id: Mapped[int] = mapped_column("mbr_sn")
    kind: Mapped[str] = mapped_column("excn_type_cd")
    idempotency_key: Mapped[uuid.UUID] = mapped_column("idem_key")
    status: Mapped[str] = db_default("stts_cd")
    no_shortfall: Mapped[bool] = db_default("lack_none_yn")
    error_code: Mapped[str | None] = mapped_column("err_cd")
    steps: Mapped[list] = db_default("stp_cn")
    warnings: Mapped[list] = db_default("warn_cn")
    tool_calls: Mapped[int] = db_default("tool_clot_cnt", SmallInteger)
    model_calls: Mapped[int] = db_default("mdl_clot_cnt", SmallInteger)
    model_name: Mapped[str | None] = mapped_column("mdl_nm")
    input_tokens: Mapped[int] = db_default("inpt_tkn_cnt")
    output_tokens: Mapped[int] = db_default("otpt_tkn_cnt")
    started_at: Mapped[datetime] = db_default("bgng_dt")
    ended_at: Mapped[datetime | None] = mapped_column("end_dt")
    version: Mapped[int] = mapped_column("ver")

    # 다시 부탁한 실행(REVISE)에만 있다. 고칠 요청안과 부탁한 글
    base_draft_id: Mapped[int | None] = mapped_column(
        "bss_drft_sn", ForeignKey("tb_asst_drft_t.sn")
    )
    revise_text: Mapped[str | None] = mapped_column("mdfcn_dmnd_cn")
    contracts: Mapped[list["RunContract"]] = relationship()
    draft: Mapped["Draft | None"] = relationship(foreign_keys="Draft.run_id")
    questions: Mapped[list["Question"]] = relationship(order_by="Question.seq")

    # 고칠 때마다 ver를 올리고, 그사이 다른 쪽이 고쳤으면 StaleDataError를 낸다
    __mapper_args__: ClassVar = {"version_id_col": version}


class RunContract(Base):
    """사용자가 체크한 약속."""

    __tablename__ = "tb_asst_excn_ctrt_d"

    run_id: Mapped[int] = mapped_column(
        "excn_sn", ForeignKey("tb_asst_excn_t.sn"), primary_key=True
    )
    contract_id: Mapped[int] = mapped_column("ctrt_sn", primary_key=True)


class Question(Base):
    """실행 중에 사용자에게 물은 것 하나와 그 답."""

    __tablename__ = "tb_asst_qstn_d"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    question_id: Mapped[uuid.UUID] = db_default("rls_id")
    run_id: Mapped[int] = mapped_column("excn_sn", ForeignKey("tb_asst_excn_t.sn"))
    seq: Mapped[int] = mapped_column("seq", SmallInteger)
    topic: Mapped[str] = mapped_column("tpc_cd")
    lender_id: Mapped[int | None] = mapped_column("crdtr_mbr_sn")
    text: Mapped[str] = mapped_column("qstn_cn")
    chips: Mapped[list] = mapped_column("chip_cn")
    answer: Mapped[str | None] = mapped_column("rspns_vl")
    remember: Mapped[bool] = db_default("mmry_yn")
    asked_at: Mapped[datetime] = db_default("qstn_dt")
    answered_at: Mapped[datetime | None] = mapped_column("rspns_dt")


class Memory(Base):
    """「이 답 기억하기」로 남긴 답. (빌린 사람, 빌려준 사람, 질문 종류)마다 한 줄이다."""

    __tablename__ = "tb_asst_mmry_m"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    memory_id: Mapped[uuid.UUID] = db_default("rls_id")
    user_id: Mapped[int] = mapped_column("mbr_sn")
    lender_id: Mapped[int | None] = mapped_column("crdtr_mbr_sn")
    topic: Mapped[str] = mapped_column("tpc_cd")
    question: Mapped[str] = mapped_column("qstn_cn")
    value: Mapped[str] = mapped_column("vl")
    first_question_id: Mapped[int | None] = mapped_column(
        "bss_qstn_sn", ForeignKey("tb_asst_qstn_d.sn")
    )
    updated_at: Mapped[datetime] = db_default("mdfcn_dt")


class Rejection(Base):
    """빌려준 사람이 거절하며 쓴 이유와 그 임베딩. 넣기만 하고 바꾸지 않는다."""

    __tablename__ = "tb_rfsl_msg_embd_d"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    change_id: Mapped[int] = mapped_column("chg_dmnd_sn", unique=True)
    lender_id: Mapped[int] = mapped_column("crdtr_mbr_sn")
    borrower_id: Mapped[int] = mapped_column("dbtr_mbr_sn")
    reason: Mapped[str] = mapped_column("rfsl_msg_cn")
    model_name: Mapped[str] = mapped_column("mdl_nm")
    vector: Mapped[list[float]] = mapped_column("embd_vctr", Vector(1536))


class Draft(Base):
    """실행이 만든 요청안."""

    __tablename__ = "tb_asst_drft_t"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    draft_id: Mapped[uuid.UUID] = db_default("rls_id")
    run_id: Mapped[int] = mapped_column("excn_sn", ForeignKey("tb_asst_excn_t.sn"))
    user_id: Mapped[int] = mapped_column("mbr_sn")
    status: Mapped[str] = db_default("stts_cd")
    title: Mapped[str] = mapped_column("ttl_nm")
    kind: Mapped[str] = mapped_column("knd_cd")
    options: Mapped[list] = db_default("optn_cn")
    sum_same: Mapped[bool] = mapped_column("sum_same_yn")
    last_day_same: Mapped[bool] = mapped_column("last_ymd_same_yn")
    payable: Mapped[bool] = mapped_column("pay_psblty_yn")
    change_requests_left: Mapped[int] = mapped_column("chg_dmnd_rmnd_cnt", SmallInteger)
    sent_at: Mapped[datetime | None] = mapped_column("sndng_dt")
    ended_at: Mapped[datetime | None] = mapped_column("end_dt")
    version: Mapped[int] = mapped_column("ver")

    items: Mapped[list["DraftItem"]] = relationship(order_by="DraftItem.id")

    __mapper_args__: ClassVar = {"version_id_col": version}


class DraftItem(Base):
    """요청안에서 약속 하나의 바꾸기 전과 후."""

    __tablename__ = "tb_asst_drft_artcl_d"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    draft_id: Mapped[int] = mapped_column("drft_sn", ForeignKey("tb_asst_drft_t.sn"))
    contract_id: Mapped[int] = mapped_column("ctrt_sn")
    lender_id: Mapped[int] = mapped_column("crdtr_mbr_sn")
    chosen: Mapped[bool] = mapped_column("chc_yn")
    before: Mapped[list] = mapped_column("bfr_inst_cn")
    after: Mapped[list] = mapped_column("aftr_inst_cn")
    reason: Mapped[str | None] = mapped_column("chg_rsn_cn")
    message: Mapped[str | None] = mapped_column("msg_cn")
    change_id: Mapped[int | None] = mapped_column("chg_sn")
    answer: Mapped[str | None] = mapped_column("rspns_cd")
    answer_reason: Mapped[str | None] = mapped_column("rspns_rsn_cn")
    answered_at: Mapped[datetime | None] = mapped_column("rspns_dt")


class OutboxEvent(Base):
    """상태 변경과 같은 트랜잭션에 넣고, 나중에 Kafka로 보내는 이벤트."""

    __tablename__ = "tb_otbx_evt_t"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    event_id: Mapped[uuid.UUID] = mapped_column("evt_id", default=uuid.uuid4)
    aggregate_id: Mapped[int] = mapped_column("aggr_sn")
    topic: Mapped[str] = mapped_column("evt_type_cd")
    payload: Mapped[dict] = mapped_column("telgm_cn")
    status: Mapped[str] = db_default("stts_cd")
    published_at: Mapped[datetime | None] = mapped_column("pstg_dt")
    created_at: Mapped[datetime] = db_default("crt_dt")


class ProcessedEvent(Base):
    """처리한 이벤트. 같은 이벤트가 다시 와도 한 번만 처리한다."""

    __tablename__ = "tb_prcs_evt_l"

    event_id: Mapped[uuid.UUID] = mapped_column("evt_id", primary_key=True)
    processed_at: Mapped[datetime] = mapped_column("prcs_dt")


class ShortfallCheck(Base):
    """갚는 날 7 · 5 · 3 · 1일 전 점검 중 마지막 결과. (사람, 갚는 날)마다 한 줄."""

    __tablename__ = "tb_asst_lack_idnty_l"

    id: Mapped[int] = mapped_column("sn", primary_key=True)
    user_id: Mapped[int] = mapped_column("mbr_sn")
    due_date: Mapped[date] = mapped_column("dudt_ymd")
    result: Mapped[str] = mapped_column("rslt_cd")
    needed: Mapped[int | None] = mapped_column("need_amt")
    expected_balance: Mapped[int | None] = mapped_column("expc_blnc")
    lacking: Mapped[int | None] = mapped_column("lack_amt")
    notified_at: Mapped[datetime | None] = mapped_column("noti_dt")
    updated_at: Mapped[datetime] = db_default("mdfcn_dt")
