"""도우미 상태 표 만들기. 시험용 PostgreSQL(TEST_DATABASE_URL)이 있어야 돈다."""

import os
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import text

from app.db.session import create_checkpoint_tables


def test_servers_starting_together_create_tables_once(sessions):
    with sessions.begin() as session:
        session.execute(
            text(
                "DROP TABLE checkpoints, checkpoint_blobs, checkpoint_writes, checkpoint_migrations"
            )
        )
    with ThreadPoolExecutor(4) as pool:
        # 한 대라도 실패하면 여기서 예외가 난다
        list(pool.map(create_checkpoint_tables, [os.environ["TEST_DATABASE_URL"]] * 4))
