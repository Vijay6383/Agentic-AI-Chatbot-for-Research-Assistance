"""Helpers that tests share. They live here and not in conftest.py, because there are several
files of that name and ``from conftest import`` gets whichever one was imported first."""

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine, text

# Every Qdrant collection and alias a test makes starts with this, so a test can never touch
# the ones the program uses. Cleanup deletes only names that start with it.
TEST_QDRANT_PREFIX = "test_"


def refuse_unless_test_database(engine: Engine) -> None:
    if not (engine.url.database or "").endswith("_test"):
        raise RuntimeError(
            f"Refusing to clean database {engine.url.database!r}: its name must end in '_test'"
        )


def empty_all_tables(engine: Engine) -> None:
    from research_assistant.db.models import Base

    refuse_unless_test_database(engine)
    names = [t.name for t in Base.metadata.sorted_tables]
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE " + ", ".join(f'"{n}"' for n in names) + " CASCADE"))


def refuse_unless_test_name(name: str) -> None:
    if not name.startswith(TEST_QDRANT_PREFIX):
        raise RuntimeError(f"Refusing to delete Qdrant name {name!r}: it is not a test name")


def delete_test_qdrant_objects(client: QdrantClient) -> None:
    """Delete the collections and aliases the tests make, and nothing else."""
    for alias in client.get_aliases().aliases:
        if alias.alias_name.startswith(TEST_QDRANT_PREFIX):
            client.update_collection_aliases(
                [
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=alias.alias_name)
                    )
                ]
            )
    for collection in client.get_collections().collections:
        if collection.name.startswith(TEST_QDRANT_PREFIX):
            refuse_unless_test_name(collection.name)
            client.delete_collection(collection.name)
