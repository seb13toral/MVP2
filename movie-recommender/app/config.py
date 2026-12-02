"""Configuración centralizada a partir de variables de entorno."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve(path_str: str) -> Path:
    """Convierte rutas relativas en absolutas respecto a la raíz del proyecto."""
    path = Path(path_str)
    return path if path.is_absolute() else BASE_DIR / path


@dataclass(frozen=True)
class Settings:
    tmdb_api_key: str
    tmdb_language: str
    tmdb_pages: int
    tmdb_concurrency: int
    local_csv_path: Path
    cache_dir: Path
    cache_format: str  # "json" | "csv"

    @property
    def cache_file(self) -> Path:
        return self.cache_dir / f"tmdb_movies.{self.cache_format}"


def load_settings() -> Settings:
    cache_format = os.getenv("CACHE_FORMAT", "json").strip().lower()
    if cache_format not in {"json", "csv"}:
        raise ValueError("CACHE_FORMAT debe ser 'json' o 'csv'")

    return Settings(
        tmdb_api_key=os.getenv("TMDB_API_KEY", "").strip(),
        tmdb_language=os.getenv("TMDB_LANGUAGE", "es-ES"),
        tmdb_pages=int(os.getenv("TMDB_PAGES", "10")),
        tmdb_concurrency=int(os.getenv("TMDB_CONCURRENCY", "8")),
        local_csv_path=_resolve(os.getenv("LOCAL_CSV_PATH", "data/sample_movies.csv")),
        cache_dir=_resolve(os.getenv("CACHE_DIR", "data/cache")),
        cache_format=cache_format,
    )


settings = load_settings()
