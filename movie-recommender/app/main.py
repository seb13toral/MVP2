"""Inicialización de FastAPI: carga del catálogo y registro de rutas."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException

from app.data_loader import CatalogError, load_catalog
from app.recommender import Recommender
from app.routes import router

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


async def build_recommender(force_refresh: bool = False) -> Recommender:
    catalog = await load_catalog(force_refresh=force_refresh)
    return Recommender(catalog)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.recommender = await build_recommender()
    logger.info("Recomendador listo con %d películas.", len(app.state.recommender))
    yield


app = FastAPI(
    title="Movie Recommender API",
    version="0.1.0",
    description="MVP de recomendación basada en contenido (TF-IDF + similitud del coseno).",
    lifespan=lifespan,
)
app.include_router(router)


@app.post("/admin/refresh", tags=["admin"])
async def refresh_catalog() -> dict[str, object]:
    """Fuerza la descarga desde TMDB, actualiza el caché y reconstruye el modelo."""
    try:
        app.state.recommender = await build_recommender(force_refresh=True)
    except CatalogError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"status": "refreshed", "movies": len(app.state.recommender)}
