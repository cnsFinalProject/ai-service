from dataclasses import dataclass, field
from datetime import date

from langchain_core.embeddings import Embeddings
from sqlalchemy.orm import Session, sessionmaker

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
    # 과거 거절 사유를 찾을 때만 쓴다
    sessions: sessionmaker[Session] | None = None
    embedder: Embeddings | None = None
    # 만든 요청안을 사용자가 부탁한 대로 고치는 실행인지
    revising: bool = False
    # 사용자가 이미 고른 약속. 「다른 약속」으로 다시 묻지 않는다
    chosen: frozenset[int] = frozenset()
    # 이번 실행에서 답한 다음 입금일. 기억한 답보다 먼저다
    told_income: date | None = None
