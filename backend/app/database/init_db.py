from sqlalchemy import text

from .connection import Base, engine
from .models import Document, Chunk
from .migrations.add_full_text_search import upgrade


def init_db() -> None:
    """Initialize database extensions, tables and migrations."""

    with engine.begin() as connection:
        # Enable pgvector support
        connection.execute(
            text("CREATE EXTENSION IF NOT EXISTS vector")
        )

        # Create missing tables
        Base.metadata.create_all(bind=connection)

        # Upgrade existing database tables
        upgrade(connection)

    print("Database initialized successfully.")
    print("Full-text search is enabled.")


if __name__ == "__main__":
    init_db()