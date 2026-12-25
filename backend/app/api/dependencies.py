
from typing import Annotated, Generator

from fastapi import Depends
from sqlalchemy.orm import Session

from ..database.connection import SessionLocal
from ..services.model_manager import ModelManager, model_manager


def get_db() -> Generator[Session, None, None]:
    """Provide a database session for each API request."""

    session = SessionLocal()

    try:
        yield session

    except Exception:
        session.rollback()
        raise

    finally:
        session.close()


def get_model_manager() -> ModelManager:
    """Provide the shared model manager instance."""

    return model_manager


DatabaseSession = Annotated[Session, Depends(get_db)]

ModelManagerDependency = Annotated[
    ModelManager,
    Depends(get_model_manager),
]
