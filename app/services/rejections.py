"""과거 거절 사유 찾기 (tb_rfsl_msg_embd_d, pgvector)."""

from langchain_core.embeddings import Embeddings
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Rejection, Setting
from app.services.runs import mask

EMBEDDING_MODEL = "text-embedding-3-small"  # 1536차원. DDL의 vector(1536)과 같아야 한다
LIMIT = 3


def search_rejections(
    sessions: sessionmaker[Session],
    embedder: Embeddings,
    user_id: int,
    lender_id: int,
    rejections: list[dict],
    query: str,
) -> list[str]:
    """이 빌려준 사람이 이 사용자에게 한 거절 중 query와 뜻이 가까운 이유를 가까운 순서로 준다.

    rejections(contract가 준 거절 목록) 중 처음 보는 것만 임베딩해 넣고 바로 찾는다.
    """
    pair = (Rejection.lender_id == lender_id, Rejection.borrower_id == user_id)
    with sessions() as session:
        saved = set(session.scalars(select(Rejection.change_id).where(*pair)))
    new = {
        r["changeId"]: mask(r["reason"])[:100]
        for r in rejections
        if r["reason"] and r["changeId"] not in saved
    }
    if not (saved or new):
        return []
    # DB 연결을 잡지 않은 채로, 새 이유와 찾을 말을 한 번에 보낸다
    *vectors, target = embedder.embed_documents([*new.values(), mask(query)])
    with sessions.begin() as session:
        # 임베딩하는 동안 탈퇴했으면 지운 거절 문장을 다시 넣지 않는다
        member = select(Setting.user_id).where(Setting.user_id == user_id).with_for_update()
        if new and session.scalar(member):
            rows = [
                {
                    "change_id": change_id,
                    "lender_id": lender_id,
                    "borrower_id": user_id,
                    "reason": reason,
                    "model_name": EMBEDDING_MODEL,
                    "vector": vector,
                }
                for (change_id, reason), vector in zip(new.items(), vectors, strict=True)
            ]
            session.execute(insert(Rejection).values(rows).on_conflict_do_nothing())
        nearest = (
            select(Rejection.reason)
            .where(*pair)
            .order_by(Rejection.vector.cosine_distance(target))
            .limit(LIMIT)
        )
        return list(session.scalars(nearest))
