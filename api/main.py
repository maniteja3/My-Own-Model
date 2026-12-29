"""FastAPI application entry point for the HELIOS AI backend."""

from __future__ import annotations

import logging
from typing import Literal
from uuid import UUID

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from psycopg import Error as PsycopgError
from psycopg import OperationalError as PsycopgOperationalError
from starlette.requests import Request
from starlette.responses import JSONResponse

from api.auth import AuthenticatedPrincipal, require_authenticated_principal
from api.memory_store import MemoryNotFoundError
from api.routes.chat import router as chat_router
from api.routes.conversations import router as conversations_router
from api.routes.memories import router as memories_router


logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str


class IdentityResponse(BaseModel):
    user_id: UUID
    subject: str
    issuer: str


app = FastAPI(
    title="HELIOS AI API",
    description="API backend for the HELIOS AI educational assistant.",
    version="0.1.0",
)
app.include_router(chat_router)
app.include_router(conversations_router)
app.include_router(memories_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.exception_handler(MemoryNotFoundError)
async def handle_missing_user_resource(
    request: Request,
    exc: MemoryNotFoundError,
) -> JSONResponse:
    logger.debug(
        "User-scoped resource not found on API path %s (%s).",
        request.url.path,
        type(exc).__name__,
    )
    return JSONResponse(
        status_code=404,
        content={"detail": "Resource not found."},
    )


@app.exception_handler(PsycopgOperationalError)
async def handle_database_unavailable(
    request: Request,
    exc: PsycopgOperationalError,
) -> JSONResponse:
    logger.error(
        "PostgreSQL is unavailable for API path %s (%s).",
        request.url.path,
        type(exc).__name__,
    )
    return JSONResponse(
        status_code=503,
        content={"detail": "Database is unavailable."},
    )


@app.exception_handler(PsycopgError)
async def handle_database_error(
    request: Request,
    exc: PsycopgError,
) -> JSONResponse:
    logger.error(
        "PostgreSQL request failed for API path %s (%s).",
        request.url.path,
        type(exc).__name__,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Database operation failed."},
    )


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    """Report that the API process is running; this does not probe PostgreSQL."""
    return HealthResponse(status="ok", service="HELIOS AI API")


@app.get("/auth/me", response_model=IdentityResponse, tags=["auth"])
def read_authenticated_identity(
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
) -> IdentityResponse:
    return IdentityResponse(
        user_id=principal.user_id,
        subject=principal.subject,
        issuer=principal.issuer,
    )
