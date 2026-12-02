"""Carga del catálogo: caché local -> TMDB -> CSV local de respaldo."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from app.config import Settings, settings as default_settings

logger = logging.getLogger(__name__)

TMDB_BASE_URL = "https://api.themoviedb.org/3"
CATALOG_COLUMNS = ["id", "title", "genre", "runtime", "tags"]


class CatalogError(RuntimeError):
    """No fue posible construir el catálogo desde ninguna fuente."""


def _safe_error(exc: Exception) -> str:
    """Describe un error sin exponer la URL (que contiene la api_key)."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__ if isinstance(exc, httpx.HTTPError) else str(exc)


# --------------------------------------------------------------------------
# Normalización
# --------------------------------------------------------------------------
def normalize_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """Valida columnas, tipos y limpia filas inservibles."""
    missing = set(CATALOG_COLUMNS) - set(df.columns)
    if missing:
        raise CatalogError(f"Faltan columnas en el catálogo: {sorted(missing)}")

    out = df[CATALOG_COLUMNS].copy()
    out["id"] = pd.to_numeric(out["id"], errors="coerce")
    out["runtime"] = pd.to_numeric(out["runtime"], errors="coerce")
    out = out.dropna(subset=["id", "title"])
    out["id"] = out["id"].astype(int)
    out["runtime"] = out["runtime"].fillna(0).astype(int)
    for col in ("title", "genre", "tags"):
        out[col] = out[col].fillna("").astype(str)

    out = out.drop_duplicates(subset="id").reset_index(drop=True)
    if out.empty:
        raise CatalogError("El catálogo quedó vacío tras la limpieza.")
    return out


def build_tags(genres: list[str], keywords: list[str], overview: str, title: str) -> str:
    """Combina géneros (repetidos para darles peso), keywords y sinopsis."""
    parts = [*genres, *genres, *keywords, overview, title]
    return " ".join(p for p in parts if p).strip()


# --------------------------------------------------------------------------
# Caché local
# --------------------------------------------------------------------------
def read_cache(path: Path) -> pd.DataFrame | None:
    """Lee el caché si existe y es válido; si está corrupto devuelve None."""
    if not path.exists():
        return None
    try:
        if path.suffix == ".json":
            df = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
        else:
            df = pd.read_csv(path)
        return normalize_catalog(df)
    except (ValueError, CatalogError, OSError) as exc:
        logger.warning("Caché ilegible (%s): %s", path, exc)
        return None


def write_cache(df: pd.DataFrame, path: Path) -> None:
    """Escribe el caché de forma atómica (archivo temporal + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(
            json.dumps(df.to_dict(orient="records"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        df.to_csv(tmp, index=False)
    tmp.replace(path)


# --------------------------------------------------------------------------
# CSV local
# --------------------------------------------------------------------------
def load_local_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise CatalogError(f"No existe el CSV local: {path}")
    return normalize_catalog(pd.read_csv(path))


# --------------------------------------------------------------------------
# TMDB
# --------------------------------------------------------------------------
async def _get_json(
    client: httpx.AsyncClient, url: str, params: dict[str, Any], retries: int = 3
) -> dict[str, Any]:
    """GET con reintentos ante 429 / errores 5xx."""
    for attempt in range(retries):
        resp = await client.get(url, params=params)
        if resp.status_code == 429:
            wait = float(resp.headers.get("Retry-After", 1 + attempt))
            await asyncio.sleep(wait)
            continue
        if resp.status_code >= 500 and attempt < retries - 1:
            await asyncio.sleep(1 + attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    raise httpx.HTTPError(f"Demasiados reintentos para {url}")


async def fetch_from_tmdb(cfg: Settings) -> pd.DataFrame:
    """Descarga películas populares y sus detalles (runtime, keywords, sinopsis)."""
    if not cfg.tmdb_api_key:
        raise CatalogError("TMDB_API_KEY no está configurada.")

    base_params = {"api_key": cfg.tmdb_api_key, "language": cfg.tmdb_language}
    sem = asyncio.Semaphore(cfg.tmdb_concurrency)

    async with httpx.AsyncClient(base_url=TMDB_BASE_URL, timeout=15.0) as client:
        # 1) IDs de películas populares
        pages = await asyncio.gather(
            *(
                _get_json(client, "/movie/popular", {**base_params, "page": p})
                for p in range(1, cfg.tmdb_pages + 1)
            )
        )
        ids = list(
            dict.fromkeys(m["id"] for page in pages for m in page.get("results", []))
        )

        # 2) Detalle por película (con keywords en la misma llamada)
        async def detail(movie_id: int) -> dict[str, Any] | None:
            async with sem:
                try:
                    return await _get_json(
                        client,
                        f"/movie/{movie_id}",
                        {**base_params, "append_to_response": "keywords"},
                    )
                except httpx.HTTPError as exc:
                    logger.warning("Se omite película %s: %s", movie_id, _safe_error(exc))
                    return None

        details = await asyncio.gather(*(detail(i) for i in ids))

    rows: list[dict[str, Any]] = []
    for d in details:
        if not d or not d.get("runtime"):
            continue
        genres = [g["name"] for g in d.get("genres", [])]
        keywords = [k["name"] for k in d.get("keywords", {}).get("keywords", [])]
        rows.append(
            {
                "id": d["id"],
                "title": d.get("title", ""),
                "genre": ", ".join(genres),
                "runtime": d["runtime"],
                "tags": build_tags(genres, keywords, d.get("overview", ""), d.get("title", "")),
            }
        )
    return normalize_catalog(pd.DataFrame(rows, columns=CATALOG_COLUMNS))


# --------------------------------------------------------------------------
# Punto de entrada
# --------------------------------------------------------------------------
async def load_catalog(
    cfg: Settings = default_settings, force_refresh: bool = False
) -> pd.DataFrame:
    """Devuelve el catálogo siguiendo la prioridad:

    1. Caché local (si existe y no se fuerza refresco).
    2. TMDB (y se guarda en caché).
    3. CSV local de respaldo.
    """
    if not force_refresh:
        cached = read_cache(cfg.cache_file)
        if cached is not None:
            logger.info("Catálogo cargado desde caché: %s", cfg.cache_file)
            return cached

    try:
        df = await fetch_from_tmdb(cfg)
        await asyncio.to_thread(write_cache, df, cfg.cache_file)
        logger.info("Catálogo descargado de TMDB (%d películas).", len(df))
        return df
    except (CatalogError, httpx.HTTPError) as exc:
        logger.warning("TMDB no disponible (%s). Usando CSV local.", _safe_error(exc))

    return load_local_csv(cfg.local_csv_path)
