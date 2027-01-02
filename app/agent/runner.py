"""시작된 실행 하나를 끝까지 돌리고, 진행과 결과를 실행 기록에 남긴다."""

import logging
from datetime import UTC, datetime, timedelta

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.messages import AIMessage, ToolMessage
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from openai import OpenAIError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.context import AgentContext
from app.agent.loop import stream_draft
from app.agent.tools.save import DraftCheckFailed
from app.clients import BackendError
from app.db.models import Draft, Question, Run
from app.services.drafts import build_draft
from app.services.runs import (
    RUN_SECONDS,
    STEPS,
    decline,
    fail,
    lock_running,
    succeed,
    working_since,
)
from app.services.signals import add_signal

log = logging.getLogger(__name__)

STEP_OF_TOOL = {
    "list_my_contracts": STEPS[0],
    "get_installments": STEPS[1],
    "get_cashflow_summary": STEPS[2],
    "search_past_rejections": STEPS[2],
}


def execute(
    sessions: sessionmaker[Session],
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver,
    context: AgentContext,
    run_id: int,
    chosen: set[int],
    step: dict | Command,
    fallback: BaseChatModel | None = None,
) -> None:
    """끝까지 돌리거나, 사용자에게 물을 것이 생기면 질문을 남기고 멈춘다."""
    thread_id, waiting = None, False
    try:
        with sessions() as session:
            thread_id = str(session.get_one(Run, run_id).run_id)
        state, asked = {}, None
        for state in stream_draft(model, checkpointer, thread_id, context, step, fallback):
            if not _record(sessions, run_id, state):
                return
            # 다른 도구와 함께 물으면 마지막 상태에는 질문이 없다
            asked = state.get("__interrupt__") or asked
        if asked:
            waiting = _wait_for_answer(sessions, run_id, asked[0].value)
            return
        if state.get("declined"):  # 저장도 같이 불렀으면 거절이 먼저다
            with sessions.begin() as session:
                if run := lock_running(session, run_id):
                    decline(session, run)
            return
        if not state.get("draft"):
            return _fail(sessions, run_id, "MODEL_ERROR")
        contracts = context.backend.borrowed_contracts(context.user_id)
        draft = build_draft(context.user_id, state["draft"], contracts, chosen)
        with sessions.begin() as session:
            # 다시 짜기 버튼과 같은 순서(요청안 → 실행)로 잠근다. 거꾸로면 서로 기다리다 멈춘다
            base = select(Run.base_draft_id).where(Run.id == run_id).scalar_subquery()
            # 보낸 소식과 겹치지 않게 아직 안 끝난 요청안도 잠근다. 소식이 먼저면 succeed가 그것을 본다
            open_draft = (Draft.user_id == context.user_id) & Draft.status.in_(("READY", "SENT"))
            session.execute(
                select(Draft.id)
                .where((Draft.id == base) | open_draft)
                .order_by(Draft.id)
                .with_for_update()
            )
            if run := lock_running(session, run_id):
                run.warnings = state["draft"]["warnings"]
                succeed(session, run, draft)
    except DraftCheckFailed:
        _fail(sessions, run_id, "CHECK_FAILED")
    except (ModelCallLimitExceededError, ToolCallLimitExceededError):
        _fail(sessions, run_id, "LIMIT_EXCEEDED")
    except (ModelError, OpenAIError) as e:
        # 오류 글에 프롬프트가 섞일 수 있어 종류만 남긴다
        log.error("실행 %s: 모델 호출 실패 %s", run_id, type(e).__name__)
        _fail(sessions, run_id, "MODEL_ERROR")
    except BackendError as e:
        log.error("실행 %s: 내부 API 실패 %s", run_id, e.code)
        _fail(sessions, run_id, "UPSTREAM_UNAVAILABLE")
    except Exception as e:  # noqa: BLE001 - 어떤 실패든 RUNNING으로 남기지 않는다
        log.error("실행 %s: 처리 실패 %s", run_id, type(e).__name__)
        _fail(sessions, run_id, "INTERNAL_ERROR")
    finally:
        # 그만두기로 상태를 지운 뒤에도 돌던 단계가 상태를 더 남겼을 수 있다
        if thread_id and not waiting:
            checkpointer.delete_thread(thread_id)


def _wait_for_answer(sessions: sessionmaker[Session], run_id: int, question: dict) -> bool:
    """질문을 남기고 NEEDS_USER로 바꾸고 알린다. 그사이 그만뒀으면 False."""
    with sessions.begin() as session:
        run = lock_running(session, run_id)
        if run is None:
            return False
        run.questions.append(
            Question(
                seq=len(run.questions) + 1,
                topic=question["topic"],
                lender_id=question["lenderId"],
                text=question["text"],
                chips=question["chips"],
            )
        )
        run.status = "NEEDS_USER"
        seq = run.questions[-1].seq
        add_signal(session, run.user_id, "ASSISTANT_QUESTION", run.run_id, seq=seq)
        return True


def _record(sessions: sessionmaker[Session], run_id: int, state: dict) -> bool:
    """지금까지의 진행을 남긴다. 그만뒀거나 시간이 지났으면 False."""
    with sessions.begin() as session:
        run = lock_running(session, run_id)
        if run is None:
            return False
        _write_progress(run, state)
        # shortcut: 단계 사이에서만 시간을 본다, 모델 호출 한 번(20초)이 걸친 만큼 늦게 끝난다
        if datetime.now(UTC) - working_since(run) > timedelta(seconds=RUN_SECONDS):
            fail(session, run, "TIMEOUT")
            return False
        return True


def _write_progress(run: Run, state: dict) -> None:
    replies = [m for m in state["messages"] if isinstance(m, AIMessage)]
    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    done = {STEP_OF_TOOL.get(m.name) for m in results if m.status != "error"}
    if state.get("plans"):
        done.add(STEPS[3])
    if state.get("draft"):
        done.add(STEPS[4])
    run.steps = [{"name": name, "done": name in done} for name in STEPS]
    run.model_calls = len(replies)
    run.tool_calls = len(results)
    usages = [m.usage_metadata for m in replies if m.usage_metadata]
    run.input_tokens = sum(u["input_tokens"] for u in usages)
    run.output_tokens = sum(u["output_tokens"] for u in usages)
    if replies:
        run.model_name = replies[-1].response_metadata.get("model_name")


def _fail(sessions: sessionmaker[Session], run_id: int, error_code: str) -> None:
    with sessions.begin() as session:
        if run := lock_running(session, run_id):
            fail(session, run, error_code)
