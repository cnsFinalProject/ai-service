from dataclasses import dataclass, field
from datetime import date

from app.clients.fake import FakeBackend
from app.services.memories import Remembered


@dataclass(frozen=True)
class AgentContext:
    """실행마다 서버가 넣는 값. 도구 인자가 아니라서 LLM이 보거나 바꿀 수 없다."""

    user_id: int
    today: date
    backend: FakeBackend
    # (빌려준 사람, 질문 종류) → 기억한 답
    memories: dict[tuple[int | None, str], Remembered] = field(default_factory=dict)
