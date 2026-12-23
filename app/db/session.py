from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings


@lru_cache
def get_sessions() -> sessionmaker[Session]:
    # hide_parameters: DB 오류 로그에 회원 번호나 요청안 내용이 찍히지 않게 한다
    engine = create_engine(get_settings().database_url, pool_pre_ping=True, hide_parameters=True)
    return sessionmaker(engine)
