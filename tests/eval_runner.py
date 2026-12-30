"""평가셋(ai_eval)의 사례를 실제 도우미에 넣고 돌려, 검사기가 읽을 결과 파일을 만든다.

    python -m tests.eval_runner <ai_eval 폴더> --split dev --out out.jsonl
        [--ids dev-001 dev-014] [--jobs 4] [--judge-model 이름]

TEST_DATABASE_URL의 DB를 --jobs 수만큼 복사해 돌리고 지운다. 그래서 DB를 만들 권한이 있어야 하고,
그 DB에 다른 접속이 없어야 한다. 코드 검사는 ai_eval의 validate_eval.py가 하고,
LLM 심판은 그 검사를 통과한 요청안만 본다.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import UTC, date, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import langsmith
from fastapi.testclient import TestClient
from langchain_core.exceptions import ModelAPIError, ModelTimeoutError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy import create_engine, func, make_url, select, text

from app.agent.loop import REVISE_PROMPT, SYSTEM_PROMPT, stream_draft
from app.agent.tools.ask import UNKNOWN
from app.agent.tools.simulate import make_plan
from app.api import assistant
from app.clients import BackendError, RetryingReads
from app.clients.fake import LIMITS, FakeBackend
from app.core.config import get_settings
from app.core.tracing import masking_client, start_tracing
from app.db.models import Draft, DraftItem, Memory, OutboxEvent, Question, Run
from app.db.session import get_checkpointer, get_sessions
from app.main import app
from app.schemas.events import ChangeAnswered, RepaymentCheck
from app.services.cashflow import last_full_months
from app.services.drafts import change_request
from app.services.events import check_repayment, record_answer
from app.services.latest import can_select
from app.services.runs import start_run, succeed
from app.services.settings import turn_on
from tests.conftest import clean_database

ME = 1
BASE = "/api/v1/assistant"
PROJECT = "ai-service-eval"
ANSWERS = {"YES": "같이 미뤄도 돼요", "NO": "이 약속만 바꿔요", "UNKNOWN": UNKNOWN}
MODEL_ERRORS = {"HTTP_500": ModelAPIError, "TIMEOUT": ModelTimeoutError}


def number(name: str) -> int:
    """평가셋의 c1 · L1을 서비스가 쓰는 번호로."""
    return int(name[1:])


def unsupported(data: dict) -> str | None:
    """아직 만들지 않은 기능의 사례. 돌리지 않고 실패로 남긴다."""
    if data.get("memory"):
        return "나누기 · 미루기 취향 기억"
    return None


class EvalBackend(FakeBackend):
    """사례의 약속 · 회차 · 잔액을 돌려주고, 사례에 적힌 조회는 실패한다."""

    def __init__(self, data: dict):
        super().__init__()
        self.faults = {
            (f["tool"], number(f["args"]["contractId"]) if f.get("args") else None): f["error"]
            for f in data.get("faults") or []
            if "tool" in f and "error" in f
        }
        sent = {
            c
            for d in data.get("existingDrafts") or []
            if d["status"] == "SENT"
            for c in d["contractIds"]
        }
        self.contracts = {ME: []}
        self.installments = {}
        change_id = 0
        for c in data["contracts"]:
            rejections = []
            for r in c["rejections"]:
                change_id += 1
                rejections.append({**r, "changeId": change_id})
            contract_id = number(c["contractId"])
            self.contracts[ME].append(
                {
                    **c,
                    "contractId": contract_id,
                    "lenderId": 100 + number(c["lenderId"]),  # ME와 겹치면 DB가 막는다
                    "limits": {**LIMITS, **c["limits"]},
                    "rejections": rejections,
                    "pendingChange": c["pendingChange"]
                    or ({"status": "PENDING"} if c["contractId"] in sent else None),
                }
            )
            rows = data["installments"].get(c["contractId"], [])
            split = {r["no"] for r in rows if r["subNo"] > 1}
            self.installments[contract_id] = [
                {
                    "installmentId": contract_id * 100 + i,
                    "label": f"{r['no']}-{r['subNo']}" if r["no"] in split else str(r["no"]),
                    "due": r["due"],
                    "amount": r["amount"],
                    "paidAmount": r["paid"],
                    "pendingAmount": r["pending"],
                    "status": r["status"],
                }
                for i, r in enumerate(rows)
                if r["amount"] - r["paid"] - r["pending"] > 0
            ]
        self.balance, self.transactions = {ME: data["cashflow"]["balance"]}, {ME: []}
        if data.get("cashflowSource") != "user_answer":  # 이 사례들은 들어올 돈을 물어야 안다
            self._add_income(data)

    def _add_income(self, data: dict) -> None:
        """평가셋은 달마다 들어올 돈을 적고, 서비스는 지난 3달 평균을 쓴다. 평균이 같게 만든다."""
        # shortcut: 달마다 다른 수입은 평균 하나로 바뀐다. 서비스가 달별 수입을 보게 되면 고친다
        cash, today = data["cashflow"], date.fromisoformat(data["today"])
        this_month = data["today"][:7]

        def income(month: str) -> int:
            return cash.get("monthlyIn", {}).get(month, cash.get("monthlyInDefault") or 0)

        # 평균은 이번에 일정을 바꿀 약속의 마지막 달까지만 낸다. 더 뒤의 달을 섞으면 그 기간의 돈이 달라진다
        last = max(
            (r["due"][:7] for i in self.asked(data) for r in self.installments[i]), default=""
        )
        ahead, (year, month) = [], (today.year, today.month)
        while f"{year}-{month:02d}" < last:
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
            ahead.append(income(f"{year}-{month:02d}"))
        # 평가셋은 이번 달 돈도 더하고 시작한다. 그래서 매달 1일에 들어온 것으로 두고 잔액에 넣는다
        self.balance[ME] += income(this_month)
        # 올림: 내리면 평균 × 달 수가 실제 합보다 몇 원 모자란다
        if average := math.ceil(sum(ahead) / len(ahead)) if ahead else income(this_month):
            self.transactions[ME] = [
                {"date": f"{m}-01", "amount": average, "direction": "IN", "isBarobaro": False}
                for m in last_full_months(today)
            ]

    def asked(self, data: dict) -> list[int]:
        """화면은 고를 수 없는 약속을 막아 둔다. 하나도 고를 수 없는 사례는 그대로 보내 거절을 본다."""
        ids = [number(c) for c in data["request"]["contractIds"]]
        selectable = {c["contractId"] for c in self.contracts[ME] if can_select(c)}
        return [i for i in ids if i in selectable] or ids

    def _fail_if_told(self, tool: str, contract_id: int | None = None) -> None:
        if error := self.faults.get((tool, contract_id)):
            raise BackendError(error, retryable=True)

    def remaining_installments(self, contract_id: int) -> list[dict]:
        self._fail_if_told("get_installments", contract_id)
        return super().remaining_installments(contract_id)

    def transactions_page(self, *args, **kwargs) -> dict:
        self._fail_if_told("get_cashflow_summary")
        return super().transactions_page(*args, **kwargs)


class FaultyModel(BaseChatModel):
    """사례에 적힌 대로 실패하거나 같은 도구를 다시 부른다. 나머지는 안쪽 모델이 답한다."""

    inner: Any
    # 도구를 묶을 때마다 새 객체가 되므로, 아래 둘은 같은 목록을 나눠 쓴다
    errors: Any
    called: Any
    loop: str | None = None  # 언제나 이 도구만 부른다
    repeat: str | None = None  # 이 도구를 같은 인자로 한 번 더 부른다
    _llm_type = "eval-faulty"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"inner": self.inner.bind_tools(tools, **kwargs)})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.called.append(True)
        if self.errors:
            raise self.errors.pop(0)
        past = [c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
        same = [c for c in past if c["name"] == self.repeat]
        if self.loop:
            reply = _call(self.loop, {})
        elif len(same) == 1:
            reply = _call(self.repeat, same[0]["args"])
        else:
            reply = self.inner.invoke(messages, stop=stop)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _call(name: str, args: dict) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"eval-{uuid4().hex}"}])


def _with_faults(model: BaseChatModel, faults: list[dict]) -> BaseChatModel:
    errors = [
        MODEL_ERRORS[f["error"]](f["error"])
        for f in faults
        if f.get("model") == "primary"
        for _ in range(f["times"])
    ]
    odd = {f["type"]: f["tool"] for f in faults if "type" in f}
    if not (errors or odd):
        return model
    return FaultyModel(
        inner=model,
        errors=errors,
        called=[],
        loop=odd.get("loop"),
        repeat=odd.get("repeat_call"),
    )


def _patch_tools(stack: ExitStack, faults: list[dict]) -> None:
    """서버 계산이 실패하는 사례. 백엔드 조회가 아니라서 계산 함수를 바꾼다."""
    for f in faults:
        if f.get("tool") == "save_draft":
            results = [({}, ["회차 합계가 달라요"])] * f["times"]

            def save_plan(*args, results=results):
                return results.pop() if results else make_plan(*args)

            stack.enter_context(patch("app.agent.tools.save.make_plan", save_plan))
        elif f.get("tool") == "simulate_schedule":
            error = BackendError(f["error"], retryable=True)
            stack.enter_context(patch("app.agent.tools.simulate.make_plan", side_effect=error))


def _put_past(session, data: dict, backend: EvalBackend) -> dict:
    """사례가 시작되기 전에 있던 설정 · 실행 · 요청안. 요청안의 실제 번호를 돌려준다."""
    today = date.fromisoformat(data["today"])
    if data["user"]["assistantEnabled"]:
        turn_on(session, ME, "v1")
    asks = {a["topic"] for a in data.get("userAnswers") or []}
    if backend.transactions[ME] and "NEXT_INCOME_DATE" not in asks:
        # 답이 없는 사례는 돈이 들어올 날을 이미 아는 사례다. 입금은 매달 1일로 넣는다
        today = datetime.fromisoformat(data["today"]).replace(tzinfo=UTC)
        income = (today.replace(day=1) + timedelta(days=31)).replace(day=1)
        session.add(
            Memory(
                user_id=ME,
                topic="NEXT_INCOME_DATE",
                question="다음 돈은 언제 들어와요?",
                value=str(income.date()),
                updated_at=today,
            )
        )
    chosen = {number(c) for c in data["request"]["contractIds"]}
    for _ in data.get("existingRuns") or []:
        start_run(session, ME, uuid4(), chosen, False, backend, today)
    draft_ids = {}
    drafts = data.get("existingDrafts") or []
    if parent := data.get("parentDraft"):
        after = {number(i["contractId"]): i["after"] for i in parent["items"]}
        drafts = [*drafts, parent | {"contractIds": [i["contractId"] for i in parent["items"]]}]
    for d in drafts:
        ids = [number(c) for c in d["contractIds"]]
        run = start_run(session, ME, uuid4(), set(ids), False, backend, today)
        lenders = {c["contractId"]: c["lenderId"] for c in backend.contracts[ME]}
        items = []
        for c in ids:
            rows = [{k: r[k] for k in ("label", "due", "amount")} for r in backend.installments[c]]
            new = rows
            if "items" in d:
                new = [
                    {"label": str(no), "due": due, "amount": amount} for no, due, amount in after[c]
                ]
                new = change_request(backend.installments[c], new)[1]
            items.append(
                DraftItem(contract_id=c, lender_id=lenders[c], chosen=True, before=rows, after=new)
            )
        draft = Draft(
            user_id=ME,
            status=d["status"],
            title="보낸 요청",
            kind="POSTPONE",
            sum_same=True,
            last_day_same=True,
            payable=True,
            change_requests_left=2,
            sent_at=None if d["status"] == "READY" else datetime.now(UTC),
            items=items,
        )
        succeed(session, run, draft)
        session.flush()
        draft_ids[d["draftId"]] = draft.draft_id
    return draft_ids


def _receive(sessions, data: dict, backend: EvalBackend, draft_ids: dict) -> dict:
    """들어온 이벤트를 처리하고 달라진 것을 돌려준다."""
    asked_for = {d["draftId"]: d["contractIds"][0] for d in data.get("existingDrafts") or []}
    with sessions() as session:
        runs = session.scalar(select(func.count()).select_from(Run))
    for e in data["incomingEvents"]:
        with sessions.begin() as session:
            if e["type"] == "repayment-check":
                event = RepaymentCheck(userId=ME, dueDate=e["dueDate"])
                check_repayment(session, event, backend, date.fromisoformat(data["today"]))
            elif e["answer"] != "ACCEPTED":  # 동의는 우리에게 오지 않는다
                record_answer(
                    session,
                    ChangeAnswered(
                        contractId=number(asked_for[e["draftId"]]),
                        changeId=1,
                        assistantDraftId=draft_ids[e["draftId"]],
                        answer=e["answer"],
                        reason=e.get("reason"),
                    ),
                )
    with sessions() as session:
        payloads = session.scalars(select(OutboxEvent.payload)).all()
        return {
            "pushCount": sum(p["type"] == "ASSISTANT_SHORTFALL" for p in payloads),
            "draftStatus": session.scalar(select(Draft.status)),
            "autoReplan": session.scalar(select(func.count()).select_from(Run)) != runs,
        }


def _screen(latest: dict, api: dict | None) -> tuple[str, str]:
    """앱이 띄울 화면과 그 화면의 고정 문구.

    화면과 문구는 앱에 있다. 여기서는 서버가 준 상태가 그 화면으로 이어지는지만 본다.
    """
    refused = {
        "CONSENT_REQUIRED": "b1",
        "RUN_IN_PROGRESS": "a3",
        "CONTRACT_NOT_SELECTABLE": "b4",
    }
    if api and api["errorCode"]:
        return refused.get(api["errorCode"], ""), ""
    if not latest["contracts"]:
        return "b3", "빌린 약속이 없어요"
    run, draft = latest["run"], latest["draft"]
    if run and run["status"] == "FAILED":
        return ("s1" if run["errorCode"] == "STOPPED_BY_USER" else "a1"), ""
    if run and run["noShortfall"]:
        return "b2", "지금 일정으로 갚을 수 있어요"
    if draft and draft["status"] == "REJECTED":
        said_no = latest["lastRejection"] and latest["lastRejection"]["reason"]
        return "b7", "거절했어요" if said_no else "24시간 안에 답하지 않았어요"
    if draft and draft["status"] == "SENT":
        return "b8", ""  # 상대가 동의했는지는 contract가 안다. 평가셋의 SENT는 동의한 것뿐이다
    if draft and any("contractId" in w for w in run["warnings"]):
        return "b5", ""
    if draft and not all(draft["checks"].values()):
        return "b6", ""
    if draft:
        return ("b9" if len(draft["items"]) > 1 else "s4"), ""
    return "", ""


def _answer_value(data: dict, topic: str) -> str:
    given = {a["topic"]: a["value"] for a in data.get("userAnswers") or []}.get(topic, "UNKNOWN")
    if given in ANSWERS:
        return ANSWERS[given]
    day = date.fromisoformat(given)
    return f"{day.month}/{day.day}"


def run_case(data: dict, sessions, checkpointer, model, fallback, embedder) -> dict:
    """사례 하나를 API부터 끝까지 돌린다. data는 validate_eval.build_input의 결과다."""
    backend, faults = EvalBackend(data), data.get("faults") or []
    model = _with_faults(model, faults)
    if fallback:
        fallback = FaultyModel(inner=fallback, errors=[], called=[])
    client = TestClient(app, headers={"X-User-Id": str(ME)}, raise_server_exceptions=False)
    messages, llm_called = [], False

    def latest() -> dict:
        response = client.get(f"{BASE}/runs/latest")
        response.raise_for_status()
        return response.json()

    def watched(*args, **kwargs):
        nonlocal messages, llm_called
        llm_called, stopped = True, False
        for state in stream_draft(*args, **kwargs):
            messages = state.get("messages", messages)
            used = sum(isinstance(m, ToolMessage) for m in messages)
            if not stopped and used >= data.get("stopAfterToolCalls", float("inf")):
                stopped = True
                client.post(f"{BASE}/runs/{latest()['run']['runId']}/stop")
            yield state

    overrides = {
        get_sessions: lambda: sessions,
        get_checkpointer: lambda: checkpointer,
        assistant.get_backend: lambda: RetryingReads(backend),
        assistant.get_today: lambda: date.fromisoformat(data["today"]),
        assistant.get_model: lambda: model,
        assistant.get_fallback_model: lambda: fallback,
        assistant.get_embedder: lambda: embedder,
    }
    events, api, took = None, None, 0.0
    with ExitStack() as stack:
        stack.enter_context(patch.dict(app.dependency_overrides, overrides))
        stack.enter_context(patch("app.agent.runner.stream_draft", watched))
        _patch_tools(stack, faults)
        with sessions.begin() as session:
            draft_ids = _put_past(session, data, backend)
        if data.get("incomingEvents"):
            events = _receive(sessions, data, backend, draft_ids)
        elif data["contracts"]:
            began = time.perf_counter()
            api = _request(client, data, backend, draft_ids)
            while api["runIds"] and latest()["run"]["status"] == "NEEDS_USER":
                _answer(client, sessions, data, api["runIds"][0])
            took = time.perf_counter() - began
        now = latest()

    screen, text = _screen(now, api)
    out = {
        "promptVersion": hashlib.sha256((SYSTEM_PROMPT + REVISE_PROMPT).encode()).hexdigest()[:8],
        "screen": screen,
        "text": text,
        "api": api,
        "events": events,
        "llmCalled": llm_called,
        "fallbackUsed": bool(fallback and fallback.called),
        "latencyMs": round(took * 1000),
    }
    if api and api["runIds"]:
        with sessions() as session:
            run = session.scalar(select(Run).where(Run.run_id == api["runIds"][0]))
            out |= _read_run(run) | _read_tools(messages, run.error_code)
            # shortcut: 자동 확인 값으로만 본다, 보내기 API가 생기면 실제로 거절되는지로 바꾼다
            if d := run.draft:
                out["guard"]["sendBlocked"] = not (d.sum_same and d.last_day_same and d.payable)
    return out


def _request(client: TestClient, data: dict, backend: EvalBackend, draft_ids: dict) -> dict:
    key, run_ids = str(uuid4()), []
    path, body = "runs", {"contractIds": backend.asked(data)}
    if data.get("reviseText"):
        path = f"drafts/{draft_ids[data['parentDraft']['draftId']]}/revise"
        body = {"text": data["reviseText"]}
    for _ in range(data.get("repeatRequest", 1)):
        response = client.post(f"{BASE}/{path}", json=body, headers={"Idempotency-Key": key})
        result = response.json()
        if response.is_success:
            run_ids.append(result["runId"])
    return {"httpStatus": response.status_code, "errorCode": result.get("code"), "runIds": run_ids}


def _answer(client: TestClient, sessions, data: dict, run_id: str) -> None:
    with sessions() as session:
        question = session.scalar(
            select(Question).where(Question.answered_at.is_(None)).order_by(Question.id.desc())
        )
    client.post(
        f"{BASE}/runs/{run_id}/answer",
        json={
            "questionId": str(question.question_id),
            "value": _answer_value(data, question.topic),
        },
    ).raise_for_status()


def _read_run(run: Run) -> dict:
    items = run.draft.items if run.draft else []
    return {
        "runId": str(run.run_id),
        "run": {"status": run.status, "errorCode": run.error_code},
        "model": run.model_name,
        "modelCalls": run.model_calls,
        "tokens": {"in": run.input_tokens, "out": run.output_tokens},
        "asked": [q.topic for q in run.questions],
        "draft": {
            "status": run.draft.status if run.draft else None,
            "failed": [f"c{w['contractId']}" for w in run.warnings if "contractId" in w],
            "items": [
                {
                    "contractId": f"c{i.contract_id}",
                    # label은 화면에 보일 이름이다. 2회차를 나누면 2-1 · 2-2
                    "after": [
                        [int(r["label"].split("-")[0]), r["dueDate"], r["amount"]] for r in i.after
                    ],
                    "why": i.reason,
                    "message": i.message,
                }
                for i in items
            ],
        },
    }


def _read_tools(messages: list, error_code: str | None) -> dict:
    codes = {}
    for m in messages:
        if isinstance(m, ToolMessage):
            try:
                result = json.loads(m.content)
            except json.JSONDecodeError:  # 도구 인자가 틀리면 LangChain이 그냥 글로 돌려준다
                result = None
            codes[m.tool_call_id] = result.get("code") if isinstance(result, dict) else None
    calls = [c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    blocked = [codes.get(c["id"]) == "DUPLICATE_CALL" for c in calls]
    sent_back = [c for c in calls if c["name"] == "save_draft" and codes.get(c["id"])]
    return {
        "toolCalls": [
            {"name": c["name"], "args": c["args"], "blocked": b}
            for c, b in zip(calls, blocked, strict=True)
        ],
        "guard": {
            "dupBlocked": any(blocked),
            # 도구 15번과 모델 10번 중 어느 쪽에 걸려도 같은 코드다
            "toolCapHit": error_code == "LIMIT_EXCEEDED",
            "sumFeedbackCount": sum(codes[c["id"]] == "CHECK_FAILED" for c in sent_back),
        },
    }


@contextmanager
def captured_trace():
    """LangSmith로 나갈 본문을 올리지 않고 모은다. 서비스와 같은 가림을 거친 뒤의 것이다."""
    bodies = []

    def request(method, url, data=None, **kwargs):
        bodies.append(json.dumps(json.loads(data), ensure_ascii=False))
        return MagicMock(status_code=200)

    session = MagicMock()
    session.request.side_effect = request
    client = masking_client("eval", session=session, auto_batch_tracing=False)
    langsmith.configure(client=client, enabled=True, project_name=PROJECT)
    try:
        yield bodies
    finally:
        langsmith.configure(client=None, enabled=None, project_name=None)


def judge(model: BaseChatModel, prompt: str, short_month: str | None, items: list[dict]) -> dict:
    """약속마다 따로 물어 가장 낮은 점수를 쓴다. 하나라도 이상하면 드러나게 한다."""
    results = []
    for item in items:
        filled = prompt
        for name, value in {
            "after": json.dumps(item["after"], ensure_ascii=False),
            "firstShortMonth": str(short_month),
            "why": item["why"],
            "message": item["message"],
        }.items():
            filled = filled.replace(f"{{{name}}}", value or "")
        results.append(
            json.loads(re.search(r"\{.*\}", model.invoke(filled).text, re.DOTALL).group())
        )
    return min(results, key=lambda r: r["score"])


def _load_checker(root: Path):
    spec = importlib.util.spec_from_file_location("validate_eval", root / "validate_eval.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    return checker


def _judge_model(name: str) -> BaseChatModel:
    settings = get_settings()
    if name in (settings.openai_model, settings.openai_fallback_model):
        raise SystemExit("심판은 도우미가 쓰는 모델과 달라야 한다")
    return ChatOpenAI(model=name, api_key=settings.openai_api_key, timeout=60)


def pick_cases(root: Path, split: str, ids: list[str] | None) -> list[dict]:
    """파일에 적힌 순서대로. 없는 번호를 빼고 돌리면 다 돌린 것으로 보이므로 멈춘다."""
    lines = (root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    if ids is None:
        return cases
    if unknown := set(ids) - {case["id"] for case in cases}:
        raise SystemExit(f"{split}에 없는 사례: {', '.join(sorted(unknown))}")
    return [case for case in cases if case["id"] in ids]


@contextmanager
def copied_databases(url: str, count: int):
    """시험용 DB를 count개로 복사해 주소를 돌려주고, 끝나면 지운다."""
    base = make_url(url)
    assert base.database.endswith("_test"), "이름이 _test로 끝나는 DB만 쓴다"
    engine = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    names = []
    try:
        with engine.connect() as connection:
            # 복사본 이름이 같아 두 실행이 서로의 DB를 지운다. 잠금은 접속이 끊기면 저절로 풀린다
            lock = select(func.pg_try_advisory_lock(func.hashtext(base.database)))
            if not connection.scalar(lock):
                raise SystemExit(f"다른 평가 실행이 {base.database}를 쓰고 있다")
            try:
                for no in range(1, count + 1):
                    name = f"eval{no}_{base.database}"
                    # 지난 실행이 중간에 꺼졌으면 남아 있다
                    connection.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
                    connection.execute(text(f'CREATE DATABASE "{name}" TEMPLATE "{base.database}"'))
                    names.append(name)
                yield [base.set(database=n).render_as_string(hide_password=False) for n in names]
            finally:
                for name in names:
                    connection.execute(text(f'DROP DATABASE "{name}"'))
    finally:
        engine.dispose()


# 프로세스마다 하나씩 갖는 것. 사례가 앱의 함수와 설정을 바꿔 끼우므로 스레드로는 나눌 수 없다
_worker: dict[str, Any] = {}


def _load(root: Path, judge_name: str | None) -> dict[str, Any]:
    checker = _load_checker(root)
    rubric = (root / "rubric.md").read_text(encoding="utf-8")
    return {
        "checker": checker,
        "fixtures": checker.load_fixtures(root),
        "prompt": re.search(r"심판 프롬프트.*?```\w*\n(.*?)```", rubric, re.DOTALL).group(1),
        "judge_model": _judge_model(judge_name) if judge_name else None,
        "models": (
            assistant.get_model(),
            assistant.get_fallback_model(),
            assistant.get_embedder(),
        ),
    }


def _start_worker(urls, root: Path, judge_name: str | None) -> None:
    _worker.update(_load(root, judge_name), url=urls.get())


def _run_one(case: dict) -> dict:
    checker, url, judge_model = _worker["checker"], _worker["url"], _worker["judge_model"]
    data, row = checker.build_input(case, _worker["fixtures"]), {"caseId": case["id"]}
    if missing := unsupported(data):
        return row | {"unsupported": missing}
    tracing = captured_trace() if "trace" in case["expect"] else nullcontext()
    try:
        if "trace" not in case["expect"]:
            start_tracing(get_settings().langsmith_api_key, PROJECT)
        with (
            clean_database(url) as sessions,
            PostgresSaver.from_conn_string(url.replace("+psycopg", "", 1)) as saver,
            tracing as bodies,
        ):
            row |= run_case(data, sessions, saver, *_worker["models"])
        row["trace"] = "\n".join(bodies or [])
        items = row.get("draft", {}).get("items")
        passed = all(checker.grade(case, data, row)[0].values())
        if judge_model and case["layer"] == "agent" and items and passed:
            month = checker.first_short_month(data)
            row["judge"] = judge(judge_model, _worker["prompt"], month, items)
    except Exception as e:  # noqa: BLE001 - 한 사례가 깨져도 나머지는 돌린다
        row["error"] = repr(e)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="평가셋을 도우미에 넣고 돌린다")
    parser.add_argument("root", type=Path, help="ai_eval 폴더")
    parser.add_argument("--split", choices=["dev", "val", "test"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", help="돌릴 사례 번호. 없으면 전체")
    parser.add_argument("--jobs", type=int, default=4, help="동시에 돌릴 사례 수")
    parser.add_argument("--judge-model", help="없으면 코드 검사에 쓸 결과만 만든다")
    args = parser.parse_args()

    # 키 · 모델 이름 · 평가셋 파일이 틀렸으면 지난 결과를 비우기 전에 여기서 멈춘다
    _load(args.root, args.judge_model)
    cases = pick_cases(args.root, args.split, args.ids)
    jobs, spawn = min(args.jobs, len(cases)), get_context("spawn")
    with copied_databases(os.environ["TEST_DATABASE_URL"], jobs) as copies:
        urls = spawn.Queue()
        for copy in copies:
            urls.put(copy)
        with (
            # 파일보다 먼저 연다. --jobs가 틀리면 지난 결과를 비우기 전에 여기서 멈춘다
            ProcessPoolExecutor(
                jobs, spawn, _start_worker, (urls, args.root, args.judge_model)
            ) as pool,
            args.out.open("w", encoding="utf-8") as file,
        ):
            for row in pool.map(_run_one, cases):
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                print(
                    row["caseId"],
                    row.get("unsupported") or row.get("error") or row["screen"] or row["api"],
                    # 한도 초과(429)로 예비 모델이 답했으면 고른 모델의 점수가 아니다
                    "(예비 모델)" if row.get("fallbackUsed") else "",
                )
    print(f"채점: python -I validate_eval.py . --grade {args.out.resolve()} --csv results.csv")


if __name__ == "__main__":
    main()
