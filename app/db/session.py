import time
from functools import lru_cache

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

SETUP_LOCK = 20261223  # 상태 표를 만드는 서버끼리만 쓰는 잠금 번호


@lru_cache
def get_sessions() -> sessionmaker[Session]:
    # hide_parameters: DB 오류 로그에 회원 번호나 요청안 내용이 찍히지 않게 한다
    engine = create_engine(get_settings().database_url, pool_pre_ping=True, hide_parameters=True)
    return sessionmaker(engine)


@lru_cache
def get_checkpointer() -> BaseCheckpointSaver:
    """질문하고 멈춘 루프의 상태를 두는 곳. 표 구조는 LangGraph가 정한다."""
    pool = ConnectionPool(
        _psycopg_url(get_settings().database_url),
        min_size=1,
        kwargs={"autocommit": True, "row_factory": dict_row},
        check=ConnectionPool.check_connection,
        open=True,
    )
    return PostgresSaver(pool)


def create_checkpoint_tables(admin_database_url: str) -> None:
    """상태 표를 만들거나 새 판에 맞춘다. 서비스 계정은 표를 만들 권한이 없어 관리 계정으로 한다."""
    with PostgresSaver.from_conn_string(_psycopg_url(admin_database_url)) as saver:
        # 서버 여러 대가 같이 켜지면 표 만들기가 부딪혀 죽는다. 한 대씩 하고, 잠금은 연결이 닫히면 풀린다.
        # 기다리는 pg_advisory_lock은 setup()의 CREATE INDEX CONCURRENTLY와 서로 물려 멈추므로 쓰지 않는다
        try_lock = "SELECT pg_try_advisory_lock(%s) AS locked"
        while not saver.conn.execute(try_lock, (SETUP_LOCK,)).fetchone()["locked"]:
            time.sleep(0.2)
        saver.setup()


def _psycopg_url(url: str) -> str:
    return url.replace("+psycopg", "", 1)
