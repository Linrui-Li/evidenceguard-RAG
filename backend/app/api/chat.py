
import logging

from fastapi import (
    APIRouter,
    HTTPException,
    Response,
    status,
)

from .dependencies import (
    DatabaseSession,
    ModelManagerDependency,
)
from .documents import document_http_error
from ..schemas.chat import ChatRequest, ChatResponse
from ..services.chat_service import ChatService
from ..services.document_service import DocumentServiceError


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post(
    "",
    response_model=ChatResponse,
    summary="Ask a document question",
    responses={
        500: {
            "model": ChatResponse,
            "description": "RAG processing failed.",
        },
    },
)
def ask_question(
    request: ChatRequest,
    response: Response,
    db: DatabaseSession,
    models: ModelManagerDependency,
) -> ChatResponse:
    """Generate an evidence-grounded answer to a question."""

    service = ChatService(db, models)

    try:
        result = service.answer(request)

        if result.status == "error":
            response.status_code = (
                status.HTTP_500_INTERNAL_SERVER_ERROR
            )

        return result

    except DocumentServiceError as exc:
        raise document_http_error(exc) from exc

    except Exception as exc:
        logger.exception("Unexpected chat processing error.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process the question.",
        ) from exc
