from dataclasses import dataclass
from datetime import date

from app.clients.fake import FakeBackend


@dataclass(frozen=True)
class AgentContext:
    """실행마다 서버가 넣는 값. 도구 인자가 아니라서 LLM이 보거나 바꿀 수 없다."""

    user_id: int
    today: date
    backend: FakeBackend
