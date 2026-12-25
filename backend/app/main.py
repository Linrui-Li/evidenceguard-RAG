
from fastapi import FastAPI
import uvicorn

app = FastAPI(
    title="EvidenceGuard API",
    description="An evidence-grounded RAG system",
    version="0.1.0"
)


@app.get("/")
def root():
    return {"message": "Welcome to EvidenceGuard"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

import uvicorn

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.documents import router as documents_router
from .api.chat import router as chat_router


app = FastAPI(
    title="EvidenceGuard API",
    description=(
        "A multimodal evidence-grounded RAG system "
        "with hybrid retrieval, reranking, "
        "and validated document citations."
    ),
    version="0.1.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=[
        "GET",
        "POST",
        "DELETE",
        "OPTIONS",
    ],
    allow_headers=[
        "Content-Type",
    ],
)


app.include_router(
    documents_router,
    prefix="/api",
)

app.include_router(
    chat_router,
    prefix="/api",
)


@app.get("/", tags=["System"])
def root():
    """Return basic application information."""

    return {
        "message": "Welcome to EvidenceGuard",
        "version": "0.1.0",
        "documentation": "/docs",
    }


@app.get("/health", tags=["System"])
def health_check():
    """Report whether the API process is running."""

    return {"status": "healthy"}


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        workers=1,
    )
