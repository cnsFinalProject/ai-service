"""contract · trade 내부 API 호출 (httpx)."""


class BackendError(Exception):
    """내부 API가 준 실패. 도구 미들웨어가 {ok, code, retryable}로 바꿔 LLM에 돌려준다."""

    def __init__(self, code: str, retryable: bool = False):
        super().__init__(code)
        self.code = code
        self.retryable = retryable
