import uuid
from datetime import timedelta

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from service_support import empty_all_tables, refuse_unless_test_database
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.exc import IntegrityError

from research_assistant.config import get_settings
from research_assistant.db.migrate import alembic_config, upgrade_database
from research_assistant.db.models import (
    Base,
    Chat,
    Citation,
    Document,
    DocumentStatus,
    Message,
    Summary,
    User,
)
from research_assistant.db.session import get_engine, session_scope


def _document(user: User, content_hash: str = "h1") -> Document:
    return Document(
        user_id=user.id,
        filename="paper.pdf",
        content_hash=content_hash,
        media_type="application/pdf",
        size_bytes=10,
    )


def test_same_file_cannot_be_stored_twice_for_one_user(db, make_user):
    user = make_user()
    db.add(_document(user))
    db.commit()
    db.add(_document(user))
    with pytest.raises(IntegrityError):
        db.commit()


def test_same_file_is_allowed_for_two_users(db, make_user):
    db.add_all([_document(make_user("a@example.com")), _document(make_user("b@example.com"))])
    db.commit()
    assert len(db.scalars(select(Document)).all()) == 2


def test_deleting_a_document_keeps_its_citations(db, make_user):
    user = make_user()
    document = _document(user)
    chat = Chat(user_id=user.id, title="t")
    db.add_all([document, chat])
    db.flush()
    message = Message(chat_id=chat.id, role="assistant", content="answer [1]")
    db.add(message)
    db.flush()
    citation = Citation(
        message_id=message.id,
        marker=1,
        document_id=document.id,
        filename="paper.pdf",
        kind="document",
    )
    db.add(citation)
    db.commit()

    db.delete(document)
    db.commit()
    db.refresh(citation)

    assert citation.document_id is None
    assert citation.filename == "paper.pdf"


def test_migrations_match_models(db):
    assert compare_metadata(MigrationContext.configure(db.connection()), Base.metadata) == []


def test_session_scope_commits_and_keeps_objects_readable(db):
    with session_scope() as session:
        user = User(email="a@example.com", password_hash="x")
        session.add(user)
    assert user.email == "a@example.com"
    with session_scope() as session:
        assert session.scalars(select(User)).one().id == user.id


def test_session_scope_rolls_back_on_an_exception(db):
    with pytest.raises(RuntimeError), session_scope() as session:
        session.add(User(email="a@example.com", password_hash="x"))
        session.flush()
        raise RuntimeError("boom")
    with session_scope() as session:
        assert session.scalars(select(User)).all() == []


def test_email_is_stored_in_lowercase_by_the_model(db, make_user):
    user = make_user("Alice@Example.COM")
    db.refresh(user)
    assert user.email == "alice@example.com"


def test_database_refuses_an_uppercase_email_written_around_the_model(db):
    with pytest.raises(IntegrityError):
        db.execute(
            text(
                "INSERT INTO users (id, email, password_hash) "
                "VALUES (gen_random_uuid(), 'A@example.com', 'x')"
            )
        )


def test_status_outside_the_allowed_values_is_refused(db, make_user):
    document = _document(make_user())
    document.status = "finished"
    db.add(document)
    with pytest.raises(IntegrityError):
        db.commit()


def test_new_document_is_queued_with_no_progress(db, make_user):
    document = _document(make_user())
    db.add(document)
    db.commit()
    db.refresh(document)
    assert document.status == DocumentStatus.QUEUED
    assert document.progress == 0
    assert document.created_at.utcoffset() == timedelta(0)


def test_created_at_keeps_insert_order_within_one_transaction(db, make_user):
    user = make_user()
    chat = Chat(user_id=user.id, title="t")
    db.add(chat)
    db.flush()
    messages = [Message(chat_id=chat.id, role="user", content=str(i)) for i in range(5)]
    for message in messages:
        db.add(message)
        db.flush()
    db.commit()
    stamps = [m.created_at for m in messages]
    assert stamps == sorted(stamps)
    assert len(set(stamps)) == len(stamps)
    assert all(stamp.utcoffset() == timedelta(0) for stamp in stamps)


def test_deleting_a_user_removes_their_data(db, make_user):
    user = make_user()
    db.add(_document(user))
    db.commit()
    db.delete(user)
    db.commit()
    assert db.scalars(select(Document)).all() == []


def test_downgrade_to_empty_then_upgrade_again(db):
    db.close()
    command.downgrade(alembic_config(), "base")
    try:
        assert inspect(get_engine()).get_table_names() == ["alembic_version"]
    finally:
        upgrade_database()
    assert "documents" in inspect(get_engine()).get_table_names()


def test_cleaning_refuses_a_database_that_is_not_a_test_database():
    engine = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/assistant")
    with pytest.raises(RuntimeError, match="_test"):
        refuse_unless_test_database(engine)
    with pytest.raises(RuntimeError, match="_test"):
        empty_all_tables(engine)


def test_tests_run_against_a_test_database():
    assert get_settings().database_url.rsplit("/", 1)[1].endswith("_test")


def test_the_document_ids_of_jobs_and_citations_and_the_summaries_of_messages_are_indexed(db):
    names = {
        table: {i["name"] for i in inspect(get_engine()).get_indexes(table)}
        for table in ("jobs", "citations", "messages")
    }
    assert "ix_jobs_document_id" in names["jobs"]
    assert "ix_citations_document_id" in names["citations"]
    assert "ix_messages_summary_id" in names["messages"]


def test_a_summary_without_finished_sections_has_none_in_the_database_either(db, make_user):
    document = _document(make_user())
    db.add(document)
    db.flush()
    summary = Summary(document_id=document.id, model="m", parts=[{"text": "One."}])
    db.add(summary)
    db.commit()
    summary.parts = None
    db.commit()
    assert db.scalar(text("SELECT count(*) FROM summaries WHERE parts IS NULL")) == 1
    assert summary.seconds_left is None


def test_upgrading_queues_a_job_for_every_unfinished_document_without_one(db):
    """The version before this one processed inside the request, so a document left "queued" or
    "processing" by a stopped API has no job and would stay unfinished for ever."""
    db.close()
    command.downgrade(alembic_config(), "0001")
    ids = {
        name: uuid.uuid4()
        for name in ("queued", "processing", "has_job", "ready", "failed", "old_job_done")
    }
    try:
        with get_engine().begin() as connection:
            user_id = uuid.uuid4()
            connection.execute(
                text(
                    "INSERT INTO users (id, email, password_hash) VALUES (:i, 'a@example.com', 'x')"
                ),
                {"i": user_id},
            )
            for name, document_id in ids.items():
                status = {"has_job": "processing", "old_job_done": "processing"}.get(name, name)
                connection.execute(
                    text(
                        "INSERT INTO documents (id, user_id, filename, content_hash, media_type, "
                        "size_bytes, status) VALUES (:i, :u, :n, :n, 'text/plain', 1, :s)"
                    ),
                    {"i": document_id, "u": user_id, "n": name, "s": status},
                )
            for name, status in (("has_job", "queued"), ("old_job_done", "done")):
                connection.execute(
                    text(
                        "INSERT INTO jobs (id, kind, document_id, status) "
                        "VALUES (gen_random_uuid(), 'process', :d, :s)"
                    ),
                    {"d": ids[name], "s": status},
                )
    finally:
        upgrade_database()
    with get_engine().connect() as connection:
        queued = {
            row.document_id
            for row in connection.execute(
                text("SELECT document_id FROM jobs WHERE kind = 'process' AND status = 'queued'")
            )
        }
        total = connection.scalar(text("SELECT count(*) FROM jobs"))
    # A job for the two that had none, one more for the one whose job had ended, the old one kept.
    assert queued == {ids["queued"], ids["processing"], ids["has_job"], ids["old_job_done"]}
    assert total == 5  # nothing for the ready and the failed document, none twice
