"""Recommender tool module for MoodFlix AI.

Wraps the Analytics Engine and TMDB API Client to perform mood-aware query
expansion, filtering, weighted ranking, movie-to-movie similarity search,
and parallel TMDB metadata enrichment.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from analytics.analytics_engine import AnalyticsEngine
from .tmdb_api import TMDBApiClient

logger = logging.getLogger(__name__)


class RecommenderTool:
    """Unified recommendation tool invoked by the AI Agent."""

    def __init__(
        self,
        analytics_engine: AnalyticsEngine,
        tmdb_client: TMDBApiClient,
    ) -> None:
        self.engine = analytics_engine
        self.tmdb_client = tmdb_client

    @staticmethod
    def _build_search_text(planner_output: Dict[str, Any], user_query: str) -> str:
        """Combine raw user query, keywords, mood, intent, and genres for TF-IDF."""
        keywords = planner_output.get("search_keywords", [])
        if isinstance(keywords, list):
            kw_str = " ".join(str(k) for k in keywords)
        else:
            kw_str = str(keywords or "")

        genres = planner_output.get("genres", [])
        genre_str = " ".join(str(g) for g in genres) if isinstance(genres, list) else str(genres or "")

        parts = [
            user_query.strip(),
            kw_str.strip(),
            str(planner_output.get("mood", "") or "").strip(),
            str(planner_output.get("intent", "") or "").strip(),
            genre_str.strip(),
        ]
        combined = " ".join(p for p in parts if p).strip()
        return combined or "lighthearted entertaining drama comedy action"

    @staticmethod
    def _extract_year_str(row: pd.Series) -> Optional[str]:
        """Extract 4-digit release year string safely."""
        ry = row.get("release_year")
        if ry is not None and pd.notna(ry):
            try:
                yi = int(ry)
                if yi > 1900:
                    return str(yi)
            except (TypeError, ValueError):
                pass
        rd = row.get("release_date")
        if pd.notna(rd) and isinstance(rd, str) and "-" in rd:
            return rd.split("-")[0]
        return None

    def enrich_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enrich a ranked movies DataFrame concurrently with TMDB artwork, runtime, and trailers."""
        if df is None or df.empty:
            return pd.DataFrame()

        batch_keys: List[Tuple[str, Optional[str]]] = []
        row_years: List[Optional[str]] = []
        for _, row in df.iterrows():
            title = str(row.get("title", "") or "").strip()
            year_str = self._extract_year_str(row)
            row_years.append(year_str)
            if title:
                batch_keys.append((title, year_str))

        metadata_map = self.tmdb_client.fetch_batch_metadata(batch_keys)

        enriched_rows: List[Dict[str, Any]] = []
        for (_, row), year_str in zip(df.iterrows(), row_years):
            title = str(row.get("title", "") or "").strip()
            if not title:
                continue

            tmdb_details = metadata_map.get(
                (title, year_str),
                self.tmdb_client._get_fallback_metadata(title, year_str),
            )
            row_dict = row.to_dict()
            row_dict["poster_url"] = tmdb_details.get("local_poster_uri") or tmdb_details.get("poster_url", "")
            row_dict["remote_poster_url"] = tmdb_details.get("poster_url", "")
            row_dict["backdrop_url"] = tmdb_details.get("backdrop_url", "")
            row_dict["trailer_url"] = tmdb_details.get("trailer_url", "")

            tmdb_runtime = tmdb_details.get("runtime")
            dataset_runtime = row.get("runtime", 0)
            if tmdb_runtime and pd.notna(tmdb_runtime):
                row_dict["runtime_minutes"] = tmdb_runtime
            else:
                row_dict["runtime_minutes"] = dataset_runtime

            row_dict["release_year"] = year_str if year_str else "N/A"
            enriched_rows.append(row_dict)

        return pd.DataFrame(enriched_rows) if enriched_rows else pd.DataFrame()

    def execute_recommendation(
        self,
        planner_output: Dict[str, Any],
        user_query: str = "",
        filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Perform movie filtering, ranking, graceful filter relaxation, and TMDB enrichment."""
        filters = filters or {}
        genres = planner_output.get("genres", []) or []
        language = str(planner_output.get("language", "") or "")

        try:
            min_rating = float(planner_output.get("minimum_rating", 0.0) or 0.0)
        except (TypeError, ValueError):
            min_rating = 0.0

        top_n = int(filters.get("top_n", 10) or 10)
        sort_by = str(filters.get("sort_by", "match") or "match")
        year_range = filters.get("year_range")
        max_runtime = filters.get("max_runtime")
        strict_genres = filters.get("genres") if filters.get("strict_genres") else None

        search_query = self._build_search_text(planner_output, user_query)
        logger.info("Executing recommendation query: %s", search_query)

        search_meta: Dict[str, Any] = {"relaxed": False, "relaxed_note": "", "search_query": search_query}

        raw_recs = self.engine.recommend(
            query=search_query,
            genres=genres,
            language=language,
            min_rating=min_rating,
            top_n=top_n,
            genres_filter=strict_genres,
            year_range=year_range,
            max_runtime=max_runtime,
            sort_by=sort_by,
        )

        # Graceful relaxation when strict min_rating + language yields zero results
        if raw_recs.empty and min_rating > 0 and not filters.get("disable_relaxation"):
            relaxed_rating = max(0.0, min_rating - 1.5)
            raw_recs = self.engine.recommend(
                query=search_query,
                genres=genres,
                language=language,
                min_rating=relaxed_rating,
                top_n=top_n,
                genres_filter=strict_genres,
                year_range=year_range,
                max_runtime=max_runtime,
                sort_by=sort_by,
            )
            if not raw_recs.empty:
                search_meta["relaxed"] = True
                search_meta["relaxed_note"] = (
                    f"Widened minimum rating from {min_rating:.1f} to {relaxed_rating:.1f} "
                    "to surface relevant matches."
                )

        if raw_recs.empty:
            return pd.DataFrame(), search_meta

        return self.enrich_dataframe(raw_recs), search_meta

    def execute_similar_search(
        self,
        movie_title: str,
        top_n: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Execute movie-to-movie similarity search and enrich with TMDB metadata."""
        filters = filters or {}
        raw_similar, seed_info = self.engine.recommend_similar_to_movie(
            movie_title=movie_title,
            top_n=top_n,
            language=str(filters.get("language", "") or ""),
            min_rating=float(filters.get("min_rating") or 0.0),
            year_range=filters.get("year_range"),
            max_runtime=filters.get("max_runtime"),
        )
        if raw_similar.empty:
            return pd.DataFrame(), seed_info
        return self.enrich_dataframe(raw_similar), seed_info
