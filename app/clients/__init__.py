"""contract · trade 내부 API 호출 (httpx)."""

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed


class BackendError(Exception):
    """내부 API가 준 실패. 도구 미들웨어가 {ok, code, retryable}로 바꿔 LLM에 돌려준다."""

    def __init__(self, code: str, retryable: bool = False):
        super().__init__(code)
        self.code = code
        self.retryable = retryable


def try_read(default, read, *args):
    """다시 불러도 안 되는 조회는 default로 두고 이어 간다. 다시 해도 소용없는 실패는 그대로 낸다."""
    try:
        return read(*args)
    except BackendError as e:
        if not e.retryable:
            raise
        return default


class RetryingReads:
    """client를 감싸, 다시 해 볼 만한 실패면 두 번까지 다시 부른다. 저장하지 않는 호출만 있는 client에 쓴다."""

    def __init__(self, client):
        self._client = client

    def __getattr__(self, name: str):
        return retry(
            retry=retry_if_exception(lambda e: isinstance(e, BackendError) and e.retryable),
            stop=stop_after_attempt(3),
            wait=wait_fixed(0.2),
            reraise=True,
        )(getattr(self._client, name))
