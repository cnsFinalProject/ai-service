"""LangSmith 추적. 도우미가 부른 모델과 도구가 남는다. 긴 번호는 이 서버에서 가리고 올린다."""

import langsmith
from langsmith.anonymizer import create_anonymizer

from app.services.runs import mask


def masking_client(api_key: str, **options) -> langsmith.Client:
    # shortcut: 번호만 가린다. 이름은 도구가 돌려주지 않아 안 실린다. 사용자가 답에 직접 쓴 이름은 남는다
    # 기본 깊이 10보다 깊은 값은 가려지지 않고 올라가서, 도구 결과가 닿지 않을 만큼 늘린다
    anonymizer = create_anonymizer(lambda value, path: mask(value), max_depth=100)
    return langsmith.Client(api_key=api_key, anonymizer=anonymizer, **options)


def start_tracing(api_key: str, project: str) -> None:
    """키가 없으면 끈다. 환경에 LANGSMITH_TRACING이 켜져 있어도 가리지 않은 채 올리지 않는다."""
    if api_key:
        langsmith.configure(client=masking_client(api_key), enabled=True, project_name=project)
    else:
        langsmith.configure(enabled=False)
