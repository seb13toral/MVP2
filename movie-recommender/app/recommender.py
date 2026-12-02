"""Lógica de recomendación: filtros, TF-IDF, perfil de usuario y coseno."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieNotFoundError(LookupError):
    """Ninguno de los IDs solicitados existe en el catálogo."""


@dataclass(frozen=True)
class RecommendationResult:
    recommendations: pd.DataFrame  # columnas del catálogo + "score"
    used_ids: list[int]
    ignored_ids: list[int]


class Recommender:
    """Recomendador basado en contenido (TF-IDF sobre `tags`).

    Se construye una sola vez al arrancar y se reutiliza en cada petición.
    """

    def __init__(self, catalog: pd.DataFrame) -> None:
        self.catalog = catalog.reset_index(drop=True)
        self._vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True
        )
        # Matriz dispersa (n_películas x n_términos), filas normalizadas L2
        self.tfidf_matrix = self._vectorizer.fit_transform(self.catalog["tags"])
        self._id_to_pos: dict[int, int] = {
            int(mid): pos for pos, mid in enumerate(self.catalog["id"])
        }

    # ------------------------------------------------------------------
    # Consultas simples
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.catalog)

    def get_movie(self, movie_id: int) -> pd.Series | None:
        pos = self._id_to_pos.get(movie_id)
        return None if pos is None else self.catalog.iloc[pos]

    def filter_movies(
        self, genre: str | None = None, max_runtime: int | None = None
    ) -> pd.DataFrame:
        """Filtra por género (case-insensitive, coincidencia exacta) y duración."""
        mask = np.ones(len(self.catalog), dtype=bool)
        if genre:
            wanted = genre.strip().lower()
            mask &= self.catalog["genre"].map(
                lambda g: wanted in {p.strip().lower() for p in g.split(",")}
            ).to_numpy()
        if max_runtime is not None:
            mask &= (self.catalog["runtime"] <= max_runtime).to_numpy()
        return self.catalog[mask]

    # ------------------------------------------------------------------
    # Recomendaciones
    # ------------------------------------------------------------------
    def _rank(
        self,
        profile: np.ndarray,
        exclude_positions: set[int],
        top_n: int,
        max_runtime: int | None,
    ) -> pd.DataFrame:
        """Ordena el catálogo por similitud con `profile` aplicando exclusiones."""
        scores = cosine_similarity(profile, self.tfidf_matrix).ravel()

        valid = np.ones(len(self.catalog), dtype=bool)
        if exclude_positions:
            valid[list(exclude_positions)] = False
        if max_runtime is not None:
            valid &= (self.catalog["runtime"] <= max_runtime).to_numpy()

        candidates = np.flatnonzero(valid)
        # Orden descendente por score; desempate estable por posición
        order = candidates[np.argsort(-scores[candidates], kind="stable")][:top_n]

        result = self.catalog.iloc[order].copy()
        result["score"] = np.round(scores[order], 4)
        return result

    def recommend_from_liked(
        self,
        liked_ids: list[int],
        top_n: int = 5,
        max_runtime: int | None = None,
    ) -> RecommendationResult:
        """Recomienda a partir de varias películas que le gustaron al usuario."""
        unique_ids = list(dict.fromkeys(liked_ids))  # dedup conservando orden
        used = [i for i in unique_ids if i in self._id_to_pos]
        ignored = [i for i in unique_ids if i not in self._id_to_pos]
        if not used:
            raise MovieNotFoundError(f"Ninguno de los IDs existe: {unique_ids}")

        positions = [self._id_to_pos[i] for i in used]
        # Perfil = vector promedio de las películas que le gustaron
        profile = np.asarray(self.tfidf_matrix[positions].mean(axis=0))

        recs = self._rank(profile, set(positions), top_n, max_runtime)
        return RecommendationResult(recs, used, ignored)

    def similar_to(
        self, movie_id: int, top_n: int = 5, max_runtime: int | None = None
    ) -> RecommendationResult:
        """Recomendación individual (caso particular de una sola película)."""
        return self.recommend_from_liked([movie_id], top_n, max_runtime)
