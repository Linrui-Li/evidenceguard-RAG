from sqlalchemy import text
from sqlalchemy.engine import Connection


def upgrade(connection: Connection) -> None:
    """Add full-text search support to the chunks table."""

    connection.execute(
        text(
            """
            ALTER TABLE chunks
            ADD COLUMN IF NOT EXISTS search_vector TSVECTOR
            GENERATED ALWAYS AS (
                to_tsvector('simple'::regconfig, content)
            ) STORED NOT NULL;
            """
        )
    )

    connection.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_chunks_search_vector
            ON chunks
            USING GIN (search_vector);
            """
        )
    )