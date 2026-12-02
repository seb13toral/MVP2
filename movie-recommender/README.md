# Movie Recommender API (MVP)

API backend de recomendación de películas **basada en contenido**: TF-IDF sobre
`tags` + similitud del coseno, con perfil de usuario construido a partir de
**varias** películas que le gustaron.

Stack: FastAPI · pandas · numpy · scikit-learn · httpx · pydantic · python-dotenv.

## Estructura

```
movie-recommender/
├── app/
│   ├── main.py          # FastAPI, lifespan (carga catálogo) y registro de rutas
│   ├── config.py        # Variables de entorno y rutas de caché
│   ├── schemas.py       # Modelos Pydantic (peticiones, respuestas, Movie/User/Interaction)
│   ├── data_loader.py   # Caché local -> TMDB -> CSV de respaldo
│   ├── recommender.py   # Filtros, TF-IDF, perfil de usuario y coseno
│   └── routes.py        # Endpoints HTTP (sin lógica pesada)
├── data/
│   ├── cache/           # tmdb_movies.json | tmdb_movies.csv (se genera solo)
│   └── sample_movies.csv  # 40 películas de ejemplo para trabajar sin API key
├── tests/test_api.py
├── requirements.txt
├── pytest.ini
└── .env.example
```

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # y edita los valores
```

## Variables de entorno

| Variable | Por defecto | Descripción |
|---|---|---|
| `TMDB_API_KEY` | _(vacía)_ | API key v3 de TMDB. Sin ella se usa el CSV local. |
| `TMDB_LANGUAGE` | `es-ES` | Idioma de sinopsis y géneros. |
| `TMDB_PAGES` | `10` | Páginas de `/movie/popular` (20 películas por página). |
| `TMDB_CONCURRENCY` | `8` | Peticiones simultáneas a TMDB. |
| `LOCAL_CSV_PATH` | `data/sample_movies.csv` | CSV de respaldo. |
| `CACHE_DIR` | `data/cache` | Carpeta del caché. |
| `CACHE_FORMAT` | `json` | `json` o `csv`. |

### Origen del catálogo (prioridad)

1. **Caché** `data/cache/tmdb_movies.{json|csv}` si existe y es válido.
2. **TMDB** (si hay `TMDB_API_KEY`, o si el caché no existe / se fuerza refresco); el resultado se guarda en caché.
3. **CSV local** de respaldo si TMDB falla o no hay API key.

Para refrescar desde TMDB sin reiniciar: `POST /admin/refresh`.

## Ejecutar

```bash
uvicorn app.main:app --reload
```

Documentación interactiva: http://127.0.0.1:8000/docs

## Ejemplos

```bash
# Salud / tamaño del catálogo
curl http://127.0.0.1:8000/health

# Filtrar películas (género insensible a mayúsculas + duración máxima)
curl "http://127.0.0.1:8000/movies?genre=comedy&max_runtime=95&limit=10"

# Recomendaciones a partir de varias películas
curl -X POST http://127.0.0.1:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"liked_movie_ids": [1, 2, 3], "top_n": 5, "max_runtime": 130}'

# Con un ID inexistente (se ignora y se informa)
curl -X POST http://127.0.0.1:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"liked_movie_ids": [1, 2, 9999]}'

# Similares a una sola película (404 si no existe)
curl "http://127.0.0.1:8000/movies/1/recommendations?top_n=4"

# Forzar actualización desde TMDB
curl -X POST http://127.0.0.1:8000/admin/refresh
```

Respuesta de `POST /recommendations`:

```json
{
  "recommendations": [
    {"id": 5, "title": "Last Orbit", "genre": "Science Fiction, Drama", "runtime": 109, "score": 0.41}
  ],
  "used_movie_ids": [1, 2, 3],
  "ignored_movie_ids": []
}
```

Comportamiento: se deduplican los IDs conservando el orden; `404` solo si **ninguno**
existe; si hay IDs parciales se usan los válidos y se listan los ignorados;
las películas ya "likeadas" se excluyen del resultado.

## Pruebas

```bash
pytest
```

Las pruebas no necesitan red ni API key (usan el CSV de ejemplo).

## Módulos y próximos pasos

| Módulo | Qué hace | Ideal para iterar en la fase 2 |
|---|---|---|
| `config.py` | Lee `.env` y calcula la ruta del caché. | Migrar a `pydantic-settings`. |
| `schemas.py` | Contratos de la API y entidades `Movie`, `User`, `Interaction`. | Persistir `User`/`Interaction` y usar `preference_vector`. |
| `data_loader.py` | Caché atómico, TMDB asíncrono con reintentos, CSV de respaldo. | Actualizaciones incrementales, más endpoints de TMDB, TTL del caché. |
| `recommender.py` | TF-IDF (1-2 gramas), perfil = media de vectores, coseno. | **Pesos por interacción** (like/view/rating en lugar de media simple), películas no deseadas (dislike), filtrado colaborativo / **SVD** (`TruncatedSVD`) y modelo híbrido. |
| `routes.py` | Endpoints delgados. | Autenticación, paginación en recomendaciones, endpoints de usuarios/interacciones. |
| `main.py` | Lifespan y `/admin/refresh`. | Proteger `/admin`, jobs programados de refresco, **base de datos** (PostgreSQL + SQLAlchemy) e índice vectorial / ANN para catálogos grandes. |
