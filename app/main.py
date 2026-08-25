"""
CivicIntel AI Service - Main FastAPI Server Instance
"""

from typing import Any
from fastapi import FastAPI

from app.ai.embedding_engine import embedding_health_check
from app.config import settings

app = FastAPI(
    title="CivicIntel AI Engine",
    version=settings.app_version,
    description="Flagship AI decision-intelligence backend service for constituency and city development planning.",
)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Basic service health check endpoint."""
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
    }


@app.get("/ai/health", tags=["AI Engine"])
def ai_health_check() -> dict[str, Any]:
    """Diagnostic health check for underlying ML models (Embedding Engine)."""
    return embedding_health_check()

