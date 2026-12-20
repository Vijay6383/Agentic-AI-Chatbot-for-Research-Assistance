"""Alembic environment: the database address comes from the settings."""

from alembic import context

from research_assistant.db.models import Base
from research_assistant.db.session import get_engine

target_metadata = Base.metadata

with get_engine().connect() as connection:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()
