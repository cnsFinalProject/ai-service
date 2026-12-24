"""실패 응답을 Spring 서비스(common의 ErrorResponse)와 같은 모양으로 만든다."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.clients import BackendError
from app.core.errors import AppError

log = logging.getLogger(__name__)

ERRORS = {
    # common의 CommonErrorCode와 같은 문구
    "VALIDATION_FAILED": (400, "입력한 값을 다시 확인해 주세요."),
    "UNAUTHENTICATED": (401, "로그인이 필요해요."),
    "NOT_FOUND": (404, "찾는 주소가 없어요."),
    "INVALID_STATE": (409, "지금 상태에서는 할 수 없어요. 화면을 새로 불러와 주세요."),
    "REQUEST_IN_PROGRESS": (409, "같은 요청을 아직 처리하고 있어요."),
    "IDEMPOTENCY_KEY_REUSED": (422, "같은 요청 번호로 다른 내용이 들어왔어요."),
    "INTERNAL_ERROR": (500, "일시적인 오류가 생겼어요. 잠시 뒤에 다시 시도해 주세요."),
    "UPSTREAM_UNAVAILABLE": (503, "지금 연결이 원활하지 않아요. 잠시 뒤에 다시 시도해 주세요."),
    # ai만 쓰는 코드. 문구는 제안이다
    "CONSENT_REQUIRED": (422, "도우미를 켜고 동의해야 쓸 수 있어요."),
    "RUN_IN_PROGRESS": (409, "도우미가 이미 일정을 짜고 있어요."),
    "CONTRACT_NOT_SELECTABLE": (409, "지금은 일정을 바꿀 수 없는 약속이 있어요."),
    "DRAFT_NOT_FOUND": (404, "요청안을 찾을 수 없어요."),
    "RUN_NOT_FOUND": (404, "도우미 실행 기록을 찾을 수 없어요."),
    "MEMORY_NOT_FOUND": (404, "기억한 답을 찾을 수 없어요."),
}


def add_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, lambda r, e: _respond(r, e.code, details=e.details))
    app.add_exception_handler(RequestValidationError, _invalid_input)
    app.add_exception_handler(BackendError, _backend_failed)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(Exception, _unexpected)


def _invalid_input(request: Request, e: RequestValidationError) -> JSONResponse:
    # 들어온 값(input)은 돌려주지 않는다
    fields = [
        {"field": ".".join(str(p) for p in err["loc"][1:]), "reason": err["msg"]}
        for err in e.errors()
    ]
    return _respond(request, "VALIDATION_FAILED", fields=fields)


def _backend_failed(request: Request, e: BackendError) -> JSONResponse:
    log.warning("내부 API 실패 %s", e.code)
    return _respond(request, "UPSTREAM_UNAVAILABLE")


def _http_error(request: Request, e: HTTPException) -> JSONResponse:
    # common처럼 없는 주소와 틀린 메서드를 모두 NOT_FOUND로 본다
    known = {400: "VALIDATION_FAILED", 404: "NOT_FOUND", 405: "NOT_FOUND"}
    return _respond(request, known.get(e.status_code, "INTERNAL_ERROR"))


def _unexpected(request: Request, e: Exception) -> JSONResponse:
    return _respond(request, "INTERNAL_ERROR")


def _respond(
    request: Request, code: str, fields: list | None = None, details: dict | None = None
) -> JSONResponse:
    status, message = ERRORS[code]
    body = {
        "code": code,
        "message": message,
        "fieldErrors": fields or [],
        "details": details or {},
        "traceId": request.headers.get("X-Trace-Id"),
    }
    return JSONResponse(body, status_code=status)
