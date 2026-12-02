"""Modelos Pydantic: peticiones, respuestas y entidades base para escalar."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------
# Entidades de dominio (preparadas para una fase con persistencia)
# --------------------------------------------------------------------------
class Movie(BaseModel):
    """Fila del catálogo."""

    id: int
    title: str
    genre: str
    runtime: int
    tags: str


class User(BaseModel):
    """Usuario. `preference_vector` se actualizará con interacciones (fase 2)."""

    id: int
    preferred_genres: list[str] = Field(default_factory=list)
    preference_vector: list[float] | None = None


class Interaction(BaseModel):
    """Interacción usuario-película, base para pesos y filtrado colaborativo."""

    user_id: int
    movie_id: int
    action_type: Literal["like", "dislike", "view", "rating", "watchlist"]
    weight: float = 1.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# --------------------------------------------------------------------------
# Peticiones
# --------------------------------------------------------------------------
class RecommendationRequest(BaseModel):
    liked_movie_ids: list[int] = Field(
        ..., min_length=1, description="IDs de películas que le gustaron al usuario."
    )
    top_n: int = Field(default=5, ge=1, le=50)
    max_runtime: int | None = Field(
        default=None, gt=0, le=1000, description="Duración máxima en minutos."
    )


# --------------------------------------------------------------------------
# Respuestas
# --------------------------------------------------------------------------
class MovieOut(BaseModel):
    id: int
    title: str
    genre: str
    runtime: int


class RecommendedMovie(MovieOut):
    score: float = Field(..., description="Similitud del coseno (0 a 1).")


class RecommendationResponse(BaseModel):
    recommendations: list[RecommendedMovie]
    used_movie_ids: list[int]
    ignored_movie_ids: list[int] = Field(
        default_factory=list, description="IDs que no existen en el catálogo."
    )


class SimilarMoviesResponse(BaseModel):
    movie: MovieOut
    recommendations: list[RecommendedMovie]


class MoviesListResponse(BaseModel):
    total: int
    movies: list[MovieOut]
