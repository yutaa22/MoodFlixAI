"""Catalog queries for the MoodFlix browsing experience.

Reads the processed movie table and returns plain records for the UI.
Recommendation uses the existing TF-IDF ranker. Artwork is attached later
from the TMDB cache when a poster or backdrop is already known.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import pandas as pd

from analytics.analytics_engine import AnalyticsEngine


HOME_GENRES: Tuple[str, ...] = (
    "Action",
    "Comedy",
    "Drama",
    "Science Fiction",
    "Thriller",
    "Animation",
    "Romance",
    "Horror",
)


def _as_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return []


def _year(value: Any) -> Optional[int]:
    try:
        year = int(value)
    except (TypeError, ValueError):
        return None
    return year if year > 1900 else None


class Catalog:
    """Read-only views over the initialized analytics dataframe."""

    def __init__(self, engine: AnalyticsEngine) -> None:
        self.engine = engine

    @property
    def frame(self) -> pd.DataFrame:
        return self.engine._ensure_ready()

    def record(self, row: pd.Series) -> Dict[str, Any]:
        genres = _as_list(row.get("parsed_genres"))
        cast = _as_list(row.get("parsed_cast"))
        tagline = str(row.get("tagline") or "").strip()
        if tagline.lower() == "nan":
            tagline = ""
        return {
            "id": int(row["id"]),
            "title": str(row.get("title") or "Untitled"),
            "year": _year(row.get("release_year")),
            "rating": round(float(row.get("vote_average") or 0), 1),
            "votes": int(row.get("vote_count") or 0),
            "runtime": int(float(row.get("runtime") or 0)),
            "overview": str(row.get("overview") or "").strip(),
            "tagline": tagline,
            "genres": genres[:4],
            "primary_genre": str(row.get("primary_genre") or (genres[0] if genres else "Drama")),
            "language": str(row.get("original_language") or "en"),
            "director": str(row.get("director") or "").strip(),
            "cast": cast[:4],
            "poster_url": "",
            "backdrop_url": "",
            "trailer_url": "",
        }

    def _rows(self, frame: pd.DataFrame) -> List[Dict[str, Any]]:
        return [self.record(row) for _, row in frame.iterrows()]

    def by_id(self, movie_id: int) -> Optional[Dict[str, Any]]:
        matches = self.frame[self.frame["id"] == int(movie_id)]
        if matches.empty:
            return None
        return self.record(matches.iloc[0])

    def by_ids(self, movie_ids: Sequence[int]) -> List[Dict[str, Any]]:
        if not movie_ids:
            return []
        indexed = self.frame.set_index("id", drop=False)
        found: List[Dict[str, Any]] = []
        for movie_id in movie_ids:
            if movie_id in indexed.index:
                found.append(self.record(indexed.loc[movie_id]))
        return found

    def featured(self) -> Dict[str, Any]:
        df = self.frame
        pool = df[(df["vote_count"] >= 1500) & (df["overview"].str.len() > 80)]
        if pool.empty:
            pool = df[df["vote_count"] >= 200]
        pool = pool.sort_values(["weighted_rating", "popularity"], ascending=False)
        return self.record(pool.iloc[0])

    def top_rated(self, limit: int = 16) -> List[Dict[str, Any]]:
        df = self.frame[self.frame["vote_count"] >= 400]
        df = df.sort_values(["weighted_rating", "vote_count"], ascending=False).head(limit)
        return self._rows(df)

    def popular(self, limit: int = 16) -> List[Dict[str, Any]]:
        df = self.frame[self.frame["vote_count"] >= 150]
        df = df.sort_values(["popularity", "weighted_rating"], ascending=False).head(limit)
        return self._rows(df)

    def by_genre(self, genre: str, limit: int = 16) -> List[Dict[str, Any]]:
        df = self.frame[self.frame["vote_count"] >= 80]
        mask = df["parsed_genres"].apply(lambda genres: genre in _as_list(genres))
        df = df[mask].sort_values(["weighted_rating", "popularity"], ascending=False).head(limit)
        return self._rows(df)

    def genres(self) -> List[str]:
        return self.engine.get_all_genres()

    def browse(
        self,
        genre: str = "",
        sort: str = "rating",
        page: int = 1,
        page_size: int = 24,
    ) -> Tuple[List[Dict[str, Any]], int]:
        df = self.frame[self.frame["vote_count"] >= 40].copy()
        if genre:
            df = df[df["parsed_genres"].apply(lambda genres: genre in _as_list(genres))]

        if sort == "popular":
            df = df.sort_values(["popularity", "weighted_rating"], ascending=False)
        elif sort == "newest":
            df = df.sort_values(["release_year", "weighted_rating"], ascending=False)
        else:
            df = df.sort_values(["weighted_rating", "vote_count"], ascending=False)

        total = int(len(df))
        start = max(0, (max(page, 1) - 1) * page_size)
        return self._rows(df.iloc[start : start + page_size]), total

    def search_titles(self, query: str, limit: int = 18) -> List[Dict[str, Any]]:
        text = query.strip()
        if len(text) < 2:
            return []
        pattern = re.escape(text)
        df = self.frame
        title_hit = df["title"].str.contains(pattern, case=False, na=False)
        if "original_title" in df.columns:
            title_hit = title_hit | df["original_title"].astype(str).str.contains(pattern, case=False, na=False)
        hits = df[title_hit].sort_values(["popularity", "weighted_rating"], ascending=False).head(limit)
        return self._rows(hits)

    def recommend(self, plan: Dict[str, Any], query: str, limit: int = 12) -> List[Dict[str, Any]]:
        genres = plan.get("genres") if isinstance(plan.get("genres"), list) else []
        keywords = plan.get("search_keywords") if isinstance(plan.get("search_keywords"), list) else []
        search_text = " ".join(
            part
            for part in [
                query.strip(),
                " ".join(str(item) for item in keywords),
                str(plan.get("mood") or ""),
                str(plan.get("intent") or ""),
                " ".join(str(item) for item in genres),
            ]
            if part and str(part).strip()
        )
        try:
            min_rating = float(plan.get("minimum_rating") or 0)
        except (TypeError, ValueError):
            min_rating = 0.0

        language = str(plan.get("language") or "")
        ranked = self.engine.recommend(
            query=search_text or query,
            genres=[str(genre) for genre in genres],
            language=language,
            min_rating=min_rating,
            top_n=limit,
        )
        if ranked.empty and min_rating > 0:
            ranked = self.engine.recommend(
                query=search_text or query,
                genres=[str(genre) for genre in genres],
                language=language,
                min_rating=0.0,
                top_n=limit,
            )
        if ranked.empty:
            return []
        return self._rows(ranked)

    def similar(self, title: str, limit: int = 12) -> List[Dict[str, Any]]:
        ranked, _seed = self.engine.recommend_similar_to_movie(title, top_n=limit, min_rating=5.5)
        if ranked.empty:
            return []
        return self._rows(ranked)
