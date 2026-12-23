"""summaries: the finished sections and the time that is left; an index for the replies that wait
for a summary

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "summaries", sa.Column("parts", postgresql.JSONB(astext_type=sa.Text()), nullable=True)
    )
    op.add_column("summaries", sa.Column("seconds_left", sa.Integer(), nullable=True))
    op.create_index(op.f("ix_messages_summary_id"), "messages", ["summary_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_messages_summary_id"), table_name="messages")
    op.drop_column("summaries", "seconds_left")
    op.drop_column("summaries", "parts")
