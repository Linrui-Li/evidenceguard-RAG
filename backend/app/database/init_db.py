from sqlalchemy import text

from .connection import Base, engine
from .models import Document, Chunk


def init_db():
    """Initialize database extensions and tables."""

    with engine.begin() as connection:
        connection.execute(
            text("CREATE EXTENSION IF NOT EXISTS vector")
        )

    Base.metadata.create_all(bind=engine)

    print("Database tables created successfully.")


if __name__ == "__main__":
    init_db()