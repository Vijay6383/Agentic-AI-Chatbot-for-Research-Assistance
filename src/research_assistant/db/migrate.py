"""Running the migrations from code, from any current folder."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import text

from research_assistant.config import settings_or_exit
from research_assistant.db.session import get_engine

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    return config


def upgrade_database() -> None:
    """Bring the configured database to the latest schema."""
    command.upgrade(alembic_config(), "head")


# Any fixed number will do; every program that migrates must use the same one.
_MIGRATION_LOCK_KEY = 7_302_025_001


def upgrade_database_locked() -> None:
    """Like ``upgrade_database``, but programs that start together take turns.

    The lock belongs to the Postgres session, so it is released even if this program dies.
    """
    with get_engine().connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": _MIGRATION_LOCK_KEY})
        try:
            upgrade_database()
        finally:
            connection.execute(
                text("SELECT pg_advisory_unlock(:key)"), {"key": _MIGRATION_LOCK_KEY}
            )


if __name__ == "__main__":  # the migrate step of Docker Compose
    settings_or_exit()  # settings that cannot work end it with a plain message
    upgrade_database_locked()
