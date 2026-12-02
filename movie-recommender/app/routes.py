"""Endpoints HTTP. Sin lógica pesada: delegan en `Recommender`."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

from app.recommender import MovieNotFoundError, Recommender
from app.schemas import (
    MovieOut,
    MoviesListResponse,
    RecommendationRequest,
    RecommendationResponse,
    RecommendedMovie,
    SimilarMoviesResponse,
)

router = APIRouter()


def _get_recommender(request: Request) -> Recommender:
    rec: Recommender | None = getattr(request.app.state, "recommender", None)
    if rec is None:
        raise HTTPException(status_code=503, detail="El catálogo aún no está cargado.")
    return rec


def _to_movie_out(row: pd.Series) -> MovieOut:
    return MovieOut(
        id=int(row["id"]), title=row["title"], genre=row["genre"], runtime=int(row["runtime"])
    )


def _to_recommended(df: pd.DataFrame) -> list[RecommendedMovie]:
    return [
        RecommendedMovie(**_to_movie_out(row).model_dump(), score=float(row["score"]))
        for _, row in df.iterrows()
    ]


@router.get("/health")
def health(request: Request) -> dict[str, object]:
    rec = getattr(request.app.state, "recommender", None)
    return {"status": "ok", "movies": 0 if rec is None else len(rec)}


@router.get("/movies", response_model=MoviesListResponse)
def list_movies(
    request: Request,
    genre: str | None = Query(None, description="Género (insensible a mayúsculas)."),
    max_runtime: int | None = Query(None, gt=0, description="Duración máxima en minutos."),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> MoviesListResponse:
    rec = _get_recommender(request)
    filtered = rec.filter_movies(genre=genre, max_runtime=max_runtime)
    page = filtered.iloc[offset : offset + limit]
    return MoviesListResponse(
        total=len(filtered), movies=[_to_movie_out(r) for _, r in page.iterrows()]
    )


@router.post("/recommendations", response_model=RecommendationResponse)
def recommend(payload: RecommendationRequest, request: Request) -> RecommendationResponse:
    rec = _get_recommender(request)
    try:
        result = rec.recommend_from_liked(
            payload.liked_movie_ids, payload.top_n, payload.max_runtime
        )
    except MovieNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return RecommendationResponse(
        recommendations=_to_recommended(result.recommendations),
        used_movie_ids=result.used_ids,
        ignored_movie_ids=result.ignored_ids,
    )


@router.get("/movies/{movie_id}/recommendations", response_model=SimilarMoviesResponse)
def movie_recommendations(
    movie_id: int,
    request: Request,
    top_n: int = Query(5, ge=1, le=50),
    max_runtime: int | None = Query(None, gt=0),
) -> SimilarMoviesResponse:
    rec = _get_recommender(request)
    movie = rec.get_movie(movie_id)
    if movie is None:
        raise HTTPException(status_code=404, detail=f"Película {movie_id} no encontrada.")

    result = rec.similar_to(movie_id, top_n, max_runtime)
    return SimilarMoviesResponse(
        movie=_to_movie_out(movie), recommendations=_to_recommended(result.recommendations)
    )
