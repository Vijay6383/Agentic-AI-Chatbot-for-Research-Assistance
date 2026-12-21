"""The migrate step of Docker Compose runs ``python -m research_assistant.db.migrate``."""

import os
import subprocess
import sys
from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL


@pytest.fixture
def empty_database(_test_database_url: URL) -> Iterator[URL]:
    """A new empty database next to the test database, deleted afterwards."""
    url = _test_database_url.set(database=f"{_test_database_url.database}_migrate_test")
    admin = create_engine(_test_database_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'DROP DATABASE IF EXISTS "{url.database}"'))
        connection.execute(text(f'CREATE DATABASE "{url.database}"'))
    yield url
    with admin.connect() as connection:
        connection.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
    admin.dispose()


def test_the_command_brings_an_empty_database_to_the_latest_schema(empty_database: URL):
    env = {**os.environ, "DATABASE_URL": empty_database.render_as_string(hide_password=False)}
    for _ in range(2):  # a second run changes nothing and still succeeds
        done = subprocess.run(
            [sys.executable, "-m", "research_assistant.db.migrate"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
    engine = create_engine(empty_database)
    try:
        tables = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()
    assert {"users", "documents", "chunks", "chats", "messages", "alembic_version"} <= tables
