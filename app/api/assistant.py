"""앱용 API (API-AI-01 ~ 11). gateway가 /api/v1을 떼지 않고 넘긴다."""

import logging
from datetime import date, datetime
from functools import lru_cache
from typing import Annotated
from uuid import UUID
from zoneinfo import ZoneInfo

from fastapi import APIRouter, BackgroundTasks, Depends, Header
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.context import AgentContext
from app.agent.loop import first_request, revise_request
from app.agent.runner import execute
from app.agent.tools.ask import UNKNOWN
from app.clients import RetryingReads, try_read
from app.clients.fake import TODAY, FakeBackend
from app.clients.http import HttpBackend
from app.core.config import get_settings
from app.core.errors import AppError
from app.db.models import Draft, Run, acting_user
from app.db.session import get_checkpointer, get_sessions
from app.schemas.assistant import AnswerIn, MemoryIn, ReviseIn, RunIn, SettingsIn
from app.services.cashflow import can_postpone, first_shortfall, read_cashflow, read_dues
from app.services.latest import can_select, read_latest
from app.services.memories import (
    answered_income_date,
    get_memory,
    list_memories,
    load_memories,
    remember_answer,
    told_income_date,
)
from app.services.rejections import EMBEDDING_MODEL
from app.services.runs import (
    answer_question,
    discard,
    expire_runs,
    fail,
    find_same_request,
    last_reasons,
    mask,
    start_run,
)
from app.services.settings import get_setting, require_on, turn_off, turn_on

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/assistant", tags=["assistant"])


async def get_user_id(x_user_id: Annotated[str | None, Header()] = None) -> int:
    """gateway가 토큰을 확인하고 넣어 준 회원 번호. 등록자 · 수정자 칸에도 이 회원을 적는다.

    async여야 한다. def면 다른 스레드에서 돌아 acting_user 값이 엔드포인트에 전해지지 않는다.
    """
    if not (x_user_id and x_user_id.isascii() and x_user_id.isdigit()):
        raise AppError("UNAUTHENTICATED")
    user_id = int(x_user_id)
    acting_user.set(user_id)
    return user_id


@lru_cache
def get_model() -> BaseChatModel:
    settings = get_settings()
    if not (settings.openai_api_key and settings.openai_model):
        raise RuntimeError("OPENAI_API_KEY와 OPENAI_MODEL이 있어야 도우미를 실행할 수 있다")
    return _chat_model(settings.openai_model)


@lru_cache
def get_fallback_model() -> BaseChatModel | None:
    """기본 모델이 끝내 실패했을 때 부를 모델. 설정이 비어 있으면 없이 돈다."""
    name = get_settings().openai_fallback_model
    return _chat_model(name) if name else None


def _chat_model(name: str) -> ChatOpenAI:
    # 호출 한 번은 20초까지만 기다린다. 실행 전체는 60초다. 재시도는 루프의 미들웨어가 한다
    return ChatOpenAI(model=name, api_key=get_settings().openai_api_key, timeout=20, max_retries=0)


def get_embedder() -> Embeddings:
    # 원문을 그대로 보낸다. 기본값은 토큰으로 자르려고 실행 중에 토큰 표를 내려받는다
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=get_settings().openai_api_key,
        check_embedding_ctx_length=False,
        timeout=5,
        max_retries=1,
    )


@lru_cache
def get_backend() -> FakeBackend | HttpBackend:
    settings = get_settings()
    if settings.fake_data:
        logger.warning("FAKE_DATA=true라 가짜 약속 데이터로 돈다")
        return RetryingReads(FakeBackend())
    if not settings.service_token:
        raise RuntimeError(
            "SERVICE_TOKEN을 넣어야 한다 (로컬에서 가짜 데이터로 돌리려면 FAKE_DATA=true)"
        )
    return RetryingReads(
        HttpBackend(settings.contract_base_url, settings.trade_base_url, settings.service_token)
    )


def get_today() -> date:
    if get_settings().fake_data:
        return TODAY
    return datetime.now(ZoneInfo("Asia/Seoul")).date()


UserId = Annotated[int, Depends(get_user_id)]
Sessions = Annotated[sessionmaker[Session], Depends(get_sessions)]
Backend = Annotated[FakeBackend, Depends(get_backend)]
Today = Annotated[date, Depends(get_today)]
Model = Annotated[BaseChatModel, Depends(get_model)]
Fallback = Annotated[BaseChatModel | None, Depends(get_fallback_model)]
Embedder = Annotated[Embeddings, Depends(get_embedder)]
Checkpointer = Annotated[BaseCheckpointSaver, Depends(get_checkpointer)]


@router.get("/settings")
def read_settings(user_id: UserId, sessions: Sessions) -> dict:
    with sessions() as session:
        return get_setting(session, user_id)


@router.put("/settings")
def change_settings(body: SettingsIn, user_id: UserId, sessions: Sessions) -> dict:
    with sessions.begin() as session:
        if body.enabled:
            turn_on(session, user_id, body.consent_version)
        else:
            turn_off(session, user_id)
        session.flush()
        return get_setting(session, user_id)


@router.get("/runs/latest")
def latest(user_id: UserId, sessions: Sessions, backend: Backend, today: Today) -> dict:
    with sessions.begin() as session:
        if get_setting(session, user_id)["enabled"]:
            expire_runs(session, user_id, backend, today)
    with sessions.begin() as session:
        return read_latest(session, user_id, backend, today)


@router.post("/runs", status_code=202)
def create_run(
    body: RunIn,
    idempotency_key: Annotated[UUID, Header()],
    background: BackgroundTasks,
    user_id: UserId,
    sessions: Sessions,
    backend: Backend,
    today: Today,
    model: Model,
    fallback: Fallback,
    embedder: Embedder,
    checkpointer: Checkpointer,
) -> dict:
    chosen = set(body.contract_ids)
    with sessions.begin() as session:
        require_on(session, user_id)
        if same := find_same_request(session, user_id, idempotency_key, chosen):
            return _started(same)
        selectable = {c["contractId"] for c in backend.borrowed_contracts(user_id) if can_select(c)}
        if not chosen <= selectable:
            raise AppError("CONTRACT_NOT_SELECTABLE")
        dues, unread = read_dues(backend, user_id)
        memories = load_memories(session, user_id)
        told = told_income_date(memories, today)
        cashflow = try_read(None, read_cashflow, backend, user_id, today, told)
        shortfall = first_shortfall(cashflow, dues, today) if cashflow else None
        # 들어온 돈을 못 읽었으면 도우미가 물어보면 되니 시작한다
        enough = cashflow is not None and shortfall is None
        if chosen <= set(unread) or (enough and unread):
            # 바꿀 약속이 없거나, 못 읽은 약속 때문에 모자람이 없다고 말할 수 없다
            raise AppError("UPSTREAM_UNAVAILABLE")
        if shortfall and not unread and not can_postpone(cashflow, dues, selectable, today):
            # LLM을 불러도 만들 수 있는 안이 없다. 앱이 직접 요청하라고 알려 준다
            raise AppError("CONTRACT_NOT_SELECTABLE", reason="LAST_INSTALLMENT")
        run = start_run(session, user_id, idempotency_key, chosen, enough, backend, today)
        response, run_id = _started(run), run.id
        rejected = last_reasons(session, user_id, chosen)
    if not enough:
        # shortcut: 이 서버의 스레드에서 돈다. 서버가 죽으면 이어서 돌지 않고 60초 뒤 TIMEOUT이 된다,
        # 실행이 몰려 스레드가 모자라면 작업 큐로 옮긴다
        context = AgentContext(
            user_id, today, backend, memories, sessions, embedder, chosen=frozenset(chosen)
        )
        step = first_request(shortfall, chosen, rejected)
        background.add_task(
            execute, sessions, model, checkpointer, context, run_id, chosen, step, fallback
        )
    return response


@router.post("/runs/{run_id}/answer")
def answer_run(
    run_id: UUID,
    body: AnswerIn,
    background: BackgroundTasks,
    user_id: UserId,
    sessions: Sessions,
    backend: Backend,
    today: Today,
    model: Model,
    fallback: Fallback,
    embedder: Embedder,
    checkpointer: Checkpointer,
) -> dict:
    # 늦은 답은 받지 않는다. 아래 오류로 되돌려지지 않게 따로 커밋한다
    with sessions.begin() as session:
        expire_runs(session, user_id, backend, today)
    with sessions.begin() as session:
        run = _lock_mine(session, run_id, user_id)
        # 기억하기 전에 읽는다. 이 답까지 기억으로 넘기면 멈춘 질문이 답을 받지 않고 지나간다
        memories = load_memories(session, user_id)
        answer = answer_question(run, body.question_id, body.value, body.remember)
        told_income = answered_income_date(session, run, today)
        question = run.questions[-1]
        # 「잘 모르겠어요」나 날짜로 못 읽는 입금일을 기억하면 다음부터 영영 묻지 않는다
        readable = question.topic != "NEXT_INCOME_DATE" or told_income
        if body.remember and answer != UNKNOWN and readable:
            remember_answer(session, user_id, question)
        chosen = {c.contract_id for c in run.contracts}
        response, run_sn = {"status": run.status}, run.id
        revising = run.kind == "REVISE"
    context = AgentContext(
        user_id,
        today,
        backend,
        memories,
        sessions,
        embedder,
        revising,
        frozenset(chosen),
        told_income,
    )
    step = Command(resume=answer)
    background.add_task(
        execute, sessions, model, checkpointer, context, run_sn, chosen, step, fallback
    )
    return response


@router.post("/runs/{run_id}/stop")
def stop_run(run_id: UUID, user_id: UserId, sessions: Sessions) -> dict:
    with sessions.begin() as session:
        run = _lock_mine(session, run_id, user_id)
        if run.status not in ("RUNNING", "NEEDS_USER"):
            raise AppError("INVALID_STATE", status=run.status)
        fail(session, run, "STOPPED_BY_USER")
        return _started(run)


@router.post("/drafts/{draft_id}/discard")
def discard_draft(draft_id: UUID, user_id: UserId, sessions: Sessions) -> dict:
    with sessions.begin() as session:
        draft = _lock_my_draft(session, draft_id, user_id)
        _require_ready(draft)
        discard(draft)
        return {"status": draft.status}


@router.post("/drafts/{draft_id}/revise", status_code=202)
def revise_draft(
    draft_id: UUID,
    body: ReviseIn,
    idempotency_key: Annotated[UUID, Header()],
    background: BackgroundTasks,
    user_id: UserId,
    sessions: Sessions,
    backend: Backend,
    today: Today,
    model: Model,
    fallback: Fallback,
    embedder: Embedder,
    checkpointer: Checkpointer,
) -> dict:
    text = mask(body.text)
    with sessions.begin() as session:
        require_on(session, user_id)
        draft = _lock_my_draft(session, draft_id, user_id)
        # 못 읽어서 빠졌던 약속도 다시 읽게, 요청안이 아니라 처음 체크한 약속으로 돌린다
        chosen = {c.contract_id for c in session.get_one(Run, draft.run_id).contracts}
        base = {"base_draft_id": draft.id, "revise_text": text}
        # 고치고 나면 이전 요청안은 버려진다. 같은 요청의 재시도가 INVALID_STATE를 받지 않게 먼저 본다
        if same := find_same_request(session, user_id, idempotency_key, chosen, **base):
            return _started(same)
        _require_ready(draft)
        _, unread = read_dues(backend, user_id)
        if chosen <= set(unread):
            raise AppError("UPSTREAM_UNAVAILABLE")
        run = start_run(session, user_id, idempotency_key, chosen, False, backend, today, **base)
        response, run_id = _started(run), run.id
        step = revise_request(draft, text)
        memories = load_memories(session, user_id)
        told_income = answered_income_date(session, run, today)
    context = AgentContext(
        user_id,
        today,
        backend,
        memories,
        sessions,
        embedder,
        revising=True,
        chosen=frozenset(chosen),
        told_income=told_income,
    )
    background.add_task(
        execute, sessions, model, checkpointer, context, run_id, chosen, step, fallback
    )
    return response


@router.get("/memories")
def read_memories(user_id: UserId, sessions: Sessions, backend: Backend) -> dict:
    with sessions() as session:
        return {"memories": list_memories(session, user_id, backend)}


@router.put("/memories/{memory_id}")
def change_memory(memory_id: UUID, body: MemoryIn, user_id: UserId, sessions: Sessions) -> dict:
    with sessions.begin() as session:
        memory = get_memory(session, user_id, memory_id)
        memory.value, memory.updated_at = mask(body.value), func.now()
        session.flush()
        return {
            "memoryId": memory.memory_id,
            "value": memory.value,
            "updatedAt": memory.updated_at,
        }


@router.delete("/memories/{memory_id}", status_code=204)
def delete_memory(memory_id: UUID, user_id: UserId, sessions: Sessions) -> None:
    with sessions.begin() as session:
        session.delete(get_memory(session, user_id, memory_id))


def _lock_mine(session: Session, run_id: UUID, user_id: int) -> Run:
    run = session.scalar(
        select(Run).where(Run.run_id == run_id, Run.user_id == user_id).with_for_update()
    )
    if run is None:
        raise AppError("RUN_NOT_FOUND")
    return run


def _lock_my_draft(session: Session, draft_id: UUID, user_id: int) -> Draft:
    draft = session.scalar(
        select(Draft).where(Draft.draft_id == draft_id, Draft.user_id == user_id).with_for_update()
    )
    if draft is None:
        raise AppError("DRAFT_NOT_FOUND")
    return draft


def _require_ready(draft: Draft) -> None:
    """이미 보냈거나 끝난 요청안은 고치거나 버릴 수 없다."""
    if draft.status != "READY":
        raise AppError("INVALID_STATE", status=draft.status)


def _started(run: Run) -> dict:
    return {"runId": run.run_id, "status": run.status}
