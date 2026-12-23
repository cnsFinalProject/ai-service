import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def sessions():
    """infra 레포의 ai DDL을 넣어 둔 시험용 DB. 주소가 없으면 건너뛴다."""
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL이 없다")
    engine = create_engine(url)
    # 시험마다 표를 비운다. 개발 DB를 잘못 가리켜 지우는 일을 막는다
    assert engine.url.database.endswith("_test"), "이름이 _test로 끝나는 DB만 쓴다"
    with engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE tb_asst_stng_m, tb_asst_mmry_m, tb_asst_excn_t, tb_otbx_evt_t,"
                " tb_asst_lack_idnty_l, tb_prcs_evt_l CASCADE"
            )
        )
    yield sessionmaker(engine)
    engine.dispose()
