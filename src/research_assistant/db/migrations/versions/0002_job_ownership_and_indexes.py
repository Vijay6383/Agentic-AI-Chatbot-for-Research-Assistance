"""jobs: count given-back claims; indexes for the document IDs of jobs and citations;
a job for every unfinished document that has none

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "jobs", sa.Column("gave_back", sa.Integer(), server_default=sa.text("0"), nullable=False)
    )
    op.create_index(op.f("ix_jobs_document_id"), "jobs", ["document_id"], unique=False)
    # The version before this one processed a file inside the upload request, so a document it
    # left "queued" or "processing" (the API stopped) has no job and would never be finished.
    op.execute(
        """
        INSERT INTO jobs (id, kind, document_id)
        SELECT gen_random_uuid(), 'process', d.id
        FROM documents d
        WHERE d.status IN ('queued', 'processing')
          AND NOT EXISTS (
              SELECT 1 FROM jobs j
              WHERE j.document_id = d.id AND j.kind = 'process'
                AND j.status IN ('queued', 'running')
          )
        """
    )
    op.create_index(op.f("ix_citations_document_id"), "citations", ["document_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_citations_document_id"), table_name="citations")
    op.drop_index(op.f("ix_jobs_document_id"), table_name="jobs")
    op.drop_column("jobs", "gave_back")
