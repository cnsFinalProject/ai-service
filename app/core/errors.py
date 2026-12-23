class AppError(Exception):
    """요청을 처리할 수 없다. code는 API 명세의 오류 코드, details는 그 코드가 정한 값이다."""

    def __init__(self, code: str, **details):
        super().__init__(code)
        self.code = code
        self.details = details
