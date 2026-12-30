import os
from contextlib import contextmanager

import pytest
from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.db.session import create_checkpoint_tables

# 테스트는 날짜와 약속이 정해진 가짜 데이터로 돈다
os.environ["FAKE_DATA"] = "true"


@contextmanager
def clean_database(url: str):
    """infra 레포의 ai DDL을 넣어 둔 시험용 DB를 비우고 연다. 평가 실행기도 같이 쓴다."""
    engine = create_engine(url)
    # 시험마다 표를 비운다. 개발 DB를 잘못 가리켜 지우는 일을 막는다
    assert engine.url.database.endswith("_test"), "이름이 _test로 끝나는 DB만 쓴다"
    create_checkpoint_tables(url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE tb_asst_stng_m, tb_asst_mmry_m, tb_asst_excn_t, tb_otbx_evt_t,"
                " tb_asst_lack_idnty_l, tb_prcs_evt_l, tb_rfsl_msg_embd_d,"
                " checkpoints, checkpoint_blobs, checkpoint_writes CASCADE"
            )
        )
    yield sessionmaker(engine)
    engine.dispose()


@pytest.fixture
def sessions():
    """시험용 DB. 주소가 없으면 건너뛴다."""
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL이 없다")
    with clean_database(url) as sessions:
        yield sessions


@pytest.fixture
def checkpointer(sessions):
    """서비스가 쓰는 것과 같은 PostgresSaver."""
    url = os.environ["TEST_DATABASE_URL"].replace("+psycopg", "", 1)
    with PostgresSaver.from_conn_string(url) as saver:
        yield saver
