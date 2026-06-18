from __future__ import annotations

import os
import time
import uuid
import sys
import signal
from collections import defaultdict
from datetime import datetime, timedelta

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.routes import router
from utils.config import settings
from utils.logger import setup_logger, logger


# Simple in-memory rate limiter
class RateLimiter:
    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
        self.requests = defaultdict(list)
    
    def is_allowed(self, client_id: str) -> bool:
        now = datetime.now()
        minute_ago = now - timedelta(minutes=1)
        
        # Clean old requests
        self.requests[client_id] = [
            req_time for req_time in self.requests[client_id]
            if req_time > minute_ago
        ]
        
        # Check if under limit
        if len(self.requests[client_id]) >= self.requests_per_minute:
            return False
        
        self.requests[client_id].append(now)
        return True


rate_limiter = RateLimiter(requests_per_minute=settings.RATE_LIMIT_PER_MINUTE)


def validate_environment():
    """Validate required environment variables on startup."""
    required_vars = {
        'DB_HOST': settings.DB_HOST,
        'DB_PORT': settings.DB_PORT,
        'DB_NAME': settings.DB_NAME,
        'DB_USER': settings.DB_USER,
        'DB_PASSWORD': settings.DB_PASSWORD,
        'GROQ_API_KEY': settings.GROQ_API_KEY,
    }
    
    # API_SECRET_KEY is required in production
    if settings.is_production and not settings.API_SECRET_KEY:
        required_vars['API_SECRET_KEY'] = None
    
    missing = []
    for var_name, var_value in required_vars.items():
        if not var_value:
            missing.append(var_name)
    
    if missing:
        logger.error(f"Missing required environment variables: {', '.join(missing)}")
        sys.exit(1)
    
    logger.info(f"Environment variables validated successfully (ENVIRONMENT={settings.ENVIRONMENT})")


def create_app() -> FastAPI:
    setup_logger("kb_api")
    validate_environment()

    application = FastAPI(
        title="Teamium Bot",
        version="1.0.0",
        docs_url=None,
        openapi_url=None,
        redoc_url=None,
    )

    # Graceful shutdown handler
    @application.on_event("shutdown")
    async def shutdown_event():
        logger.info("Application shutdown initiated")
        # Close database connection pool if exists
        try:
            from rag.vectorstore import get_connection_pool
            pool = get_connection_pool()
            if pool:
                pool.closeall()
                logger.info("Database connection pool closed")
        except Exception as e:
            logger.error(f"Error closing connection pool: {e}")

    # Add CORS middleware
    cors_origins = settings.CORS_ORIGINS
    if cors_origins == "*":
        if settings.is_production:
            logger.warning("CORS set to wildcard in production - this is a security risk!")
        allow_origins_list = ["*"]
    else:
        allow_origins_list = [origin.strip() for origin in cors_origins.split(",")]
    
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_middleware(request: Request, call_next) -> Response:
        # Check request size
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > settings.MAX_REQUEST_SIZE:
            return JSONResponse(
                status_code=413,
                content={"error": "Request entity too large"}
            )
        
        # Rate limiting
        client_id = request.client.host if request.client else "unknown"
        if not rate_limiter.is_allowed(client_id):
            return JSONResponse(
                status_code=429,
                content={"error": "Too many requests"}
            )
        
        request_id = str(uuid.uuid4())
        start = time.perf_counter()

        response = await call_next(request)

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
        
        # Security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        if settings.is_production:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

        logger.info(
            "%s %s %d %sms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.detail},
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "details": exc.errors()},
        )

    @application.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error"},
        )

    application.include_router(router, prefix="/api/v1")
    
    # Serve static files (only if directory exists)
    static_dir = "static"
    if os.path.exists(static_dir) and os.path.isdir(static_dir):
        application.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    else:
        logger.warning(f"Static files directory '{static_dir}' not found, skipping static file serving")

    return application


app = create_app()
