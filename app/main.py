"""FastAPI application: the verification endpoints and a health check."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

from app.common import metrics
from app.common.exceptions import ServiceError, VerificationRateLimitedError
from app.common.logger import get_logger, setup_logging
from app.common.responses import error_response, success_response
from app.config import Settings, get_settings
from app.modules.verification import router as verification_router

settings = get_settings()
setup_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Log start-up and shut-down."""
    logger.info(
        "Starting video verification service",
        extra={
            "version": settings.APP_VERSION,
            "environment": settings.ENVIRONMENT,
            "stt_provider": settings.STT_PROVIDER,
        },
    )
    yield
    logger.info("Shutting down video verification service")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Selfie video verification: random head movements and spoken digits, "
        "lip sync, identity consistency and optional face match."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError):
    """Turn a ServiceError into its HTTP status and the error envelope."""
    logger.warning(
        "Request failed",
        extra={"error": exc.message, "status_code": exc.status_code, "path": request.url.path},
    )
    if request.url.path.startswith("/api/v1/verification"):
        metrics.request_refused(exc.status_code)
    headers = None
    if isinstance(exc, VerificationRateLimitedError):
        headers = {"Retry-After": str(exc.retry_after_seconds)}
    return JSONResponse(
        status_code=exc.status_code, content=error_response(exc.message), headers=headers
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    """Answer 500 without leaking internals."""
    logger.error(
        "Unhandled exception",
        extra={"error": str(exc), "error_type": type(exc).__name__, "path": request.url.path},
    )
    return JSONResponse(status_code=500, content=error_response("An unexpected error occurred"))


app.include_router(verification_router)


@app.get("/api/v1/health", tags=["health"])
async def health(settings: Settings = Depends(get_settings)):
    """Health check. No API key needed, so probes can call it."""
    return success_response(
        message="Service healthy",
        data={
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "providers": {
                "stt": settings.STT_PROVIDER,
                "video_verification": _verification_status(settings),
            },
        },
    )


def _verification_status(settings: Settings) -> str:
    """``enabled``, ``disabled``, or ``unavailable`` when switched on but not installed.

    Without the vision packages, model files or ffmpeg every call would answer
    503, so reporting it as enabled would hide the problem.
    """
    if not settings.VIDEO_VERIFICATION_ENABLED:
        return "disabled"
    from app.modules.verification.vision import vision_installed

    return "enabled" if vision_installed(settings) else "unavailable"


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics(settings: Settings = Depends(get_settings)) -> Response:
    """Prometheus metrics: counts and timings only, no personal data."""
    if not settings.METRICS_ENABLED or not metrics.AVAILABLE:
        return Response("Not found", status_code=404)
    body, content_type = metrics.render()
    return Response(body, media_type=content_type)


_TEST_PAGE = Path(__file__).resolve().parent.parent / "web" / "test_page.html"


@app.get("/test", include_in_schema=False)
async def test_page(settings: Settings = Depends(get_settings)) -> HTMLResponse:
    """Serve the browser tester, in development only."""
    if settings.ENVIRONMENT != "development" or not _TEST_PAGE.is_file():
        return HTMLResponse("Not found", status_code=404)
    return HTMLResponse(_TEST_PAGE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=settings.PORT)  # noqa: S104
