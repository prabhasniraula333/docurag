"""${message}"""

from alembic import op

revision = ${repr(up_revision)}
down_revision = ${repr(down_revision)}  # the migration before this one


def upgrade() -> None:
    op.execute("")


def downgrade() -> None:
    op.execute("")
