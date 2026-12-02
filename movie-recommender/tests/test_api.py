"""Pruebas del recomendador y de la API usando el CSV de ejemplo (sin red)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.data_loader import load_catalog, read_cache, write_cache
from app.main import app
from app.recommender import MovieNotFoundError, Recommender

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_movies.csv"


@pytest.fixture(scope="module")
def recommender() -> Recommender:
    return Recommender(pd.read_csv(SAMPLE))


@pytest.fixture(scope="module")
def client(recommender: Recommender):
    with TestClient(app) as c:
        app.state.recommender = recommender  # evita depender del entorno/caché
        yield c


# ---------------------------- Recommender --------------------------------
def test_dedup_and_ignored(recommender: Recommender) -> None:
    res = recommender.recommend_from_liked([1, 2, 1, 9999], top_n=5)
    assert res.used_ids == [1, 2]
    assert res.ignored_ids == [9999]


def test_excludes_liked_and_respects_runtime(recommender: Recommender) -> None:
    res = recommender.recommend_from_liked([1, 2, 3], top_n=10, max_runtime=110)
    recs = res.recommendations
    assert not set(recs["id"]) & {1, 2, 3}
    assert (recs["runtime"] <= 110).all()
    assert recs["score"].is_monotonic_decreasing


def test_scifi_profile_returns_scifi(recommender: Recommender) -> None:
    res = recommender.recommend_from_liked([1, 2, 3], top_n=3)
    assert all("Science Fiction" in g for g in res.recommendations["genre"])


def test_none_found_raises(recommender: Recommender) -> None:
    with pytest.raises(MovieNotFoundError):
        recommender.recommend_from_liked([9998, 9999])


def test_genre_filter_case_insensitive(recommender: Recommender) -> None:
    a = recommender.filter_movies(genre="HORROR")
    b = recommender.filter_movies(genre="horror")
    assert len(a) == len(b) > 0
    assert recommender.filter_movies(genre="horr").empty  # coincidencia exacta


# ------------------------------- API -------------------------------------
def test_post_recommendations_ok(client: TestClient) -> None:
    r = client.post("/recommendations", json={"liked_movie_ids": [1, 2, 2, 777], "top_n": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["used_movie_ids"] == [1, 2]
    assert body["ignored_movie_ids"] == [777]
    assert len(body["recommendations"]) == 3


def test_post_recommendations_404(client: TestClient) -> None:
    r = client.post("/recommendations", json={"liked_movie_ids": [777, 888]})
    assert r.status_code == 404


def test_post_recommendations_validation(client: TestClient) -> None:
    assert client.post("/recommendations", json={"liked_movie_ids": []}).status_code == 422
    assert (
        client.post("/recommendations", json={"liked_movie_ids": [1], "top_n": 0}).status_code
        == 422
    )


def test_get_movies_filters(client: TestClient) -> None:
    r = client.get("/movies", params={"genre": "comedy", "max_runtime": 95})
    assert r.status_code == 200
    movies = r.json()["movies"]
    assert movies and all("Comedy" in m["genre"] and m["runtime"] <= 95 for m in movies)


def test_movie_recommendations(client: TestClient) -> None:
    ok = client.get("/movies/1/recommendations", params={"top_n": 4})
    assert ok.status_code == 200
    assert ok.json()["movie"]["id"] == 1
    assert 1 not in [m["id"] for m in ok.json()["recommendations"]]
    assert client.get("/movies/424242/recommendations").status_code == 404


# ------------------------------ Caché ------------------------------------
@pytest.mark.parametrize("fmt", ["json", "csv"])
@pytest.mark.asyncio
async def test_cache_roundtrip_and_priority(tmp_path: Path, fmt: str) -> None:
    cfg = Settings(
        tmdb_api_key="",
        tmdb_language="es-ES",
        tmdb_pages=1,
        tmdb_concurrency=2,
        local_csv_path=SAMPLE,
        cache_dir=tmp_path,
        cache_format=fmt,
    )
    # Sin caché ni API key -> cae al CSV local
    df = await load_catalog(cfg)
    assert len(df) == 40 and read_cache(cfg.cache_file) is None

    # Con caché presente -> se lee de ahí
    write_cache(df.head(5), cfg.cache_file)
    cached = await load_catalog(cfg)
    assert len(cached) == 5

    # Caché corrupto -> se ignora y se usa el CSV
    cfg.cache_file.write_text("{no es json" if fmt == "json" else "a,b\n1", encoding="utf-8")
    assert len(await load_catalog(cfg)) == 40
