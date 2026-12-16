"""Movie ranking and scoring module for MoodFlix AI.

Computes weighted recommendation scores combining calibrated text similarity,
soft genre alignment, Bayesian rating, and log-scaled popularity.
"""

import logging
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MovieRanker:
    """Computes recommendation scores and ranks movies based on criteria."""

    def __init__(
        self,
        weight_genre: float = 0.28,
        weight_rating: float = 0.27,
        weight_popularity: float = 0.15,
        weight_similarity: float = 0.30,
    ) -> None:
        self.w_genre = weight_genre
        self.w_rating = weight_rating
        self.w_popularity = weight_popularity
        self.w_similarity = weight_similarity

        total = self.w_genre + self.w_rating + self.w_popularity + self.w_similarity
        if not np.isclose(total, 1.0):
            logger.warning("Recommendation weights sum to %.3f instead of 1.0.", total)

    def calculate_genre_match_score(
        self,
        movie_genres: List[str],
        requested_genres: List[str],
    ) -> float:
        """Compute soft overlap proportion between a movie's genres and requested genres."""
        if not requested_genres:
            return 1.0
        req_clean = {g.strip().lower() for g in requested_genres if g}
        if not req_clean:
            return 1.0
        mov_clean = {g.strip().lower() for g in movie_genres if g}
        matches = req_clean.intersection(mov_clean)
        return len(matches) / len(req_clean)

    def filter_dataset(
        self,
        df: pd.DataFrame,
        language: Optional[str] = None,
        min_rating: Optional[float] = None,
        genres_filter: Optional[List[str]] = None,
        year_range: Optional[Tuple[int, int]] = None,
        max_runtime: Optional[int] = None,
        min_votes: int = 10,
    ) -> pd.DataFrame:
        """Apply hard filters cleanly and preserve original row indices."""
        filtered_df = df.copy()

        # Filter out ultra-obscure zero/near-zero vote placeholders by default
        if min_votes > 0 and "vote_count" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["vote_count"] >= min_votes]

        if language:
            lang_clean = language.strip().lower()
            if lang_clean:
                def lang_match(row: pd.Series) -> bool:
                    orig_lang = str(row.get("original_language", "")).lower()
                    parsed_langs = [str(l).lower() for l in (row.get("parsed_languages") or [])]
                    return (orig_lang == lang_clean) or (lang_clean in parsed_langs)

                filtered_df = filtered_df[filtered_df.apply(lang_match, axis=1)]

        if min_rating is not None and min_rating > 0:
            filtered_df = filtered_df[filtered_df["vote_average"] >= float(min_rating)]

        if genres_filter:
            req_genres = {g.strip().lower() for g in genres_filter if g}
            if req_genres:
                filtered_df = filtered_df[
                    filtered_df["parsed_genres"].apply(
                        lambda gl: bool(req_genres.intersection({str(g).lower() for g in (gl or [])}))
                    )
                ]

        if year_range and len(year_range) == 2 and "release_year" in filtered_df.columns:
            y_min, y_max = int(year_range[0]), int(year_range[1])
            filtered_df = filtered_df[
                (filtered_df["release_year"] >= y_min) & (filtered_df["release_year"] <= y_max)
            ]

        if max_runtime is not None and int(max_runtime) > 0:
            filtered_df = filtered_df[
                (filtered_df["runtime"] <= int(max_runtime)) & (filtered_df["runtime"] > 0)
            ]

        logger.info("Dataset size after hard filters: %d rows", filtered_df.shape[0])
        return filtered_df

    def rank_movies(
        self,
        df: pd.DataFrame,
        similarity_scores: np.ndarray,
        requested_genres: List[str],
        top_n: int = 10,
        sort_by: str = "match",
    ) -> pd.DataFrame:
        """Compute weighted recommendation score and rank top N movies."""
        if df.empty:
            return df

        ranked = df.copy()
        sim_arr = np.asarray(similarity_scores, dtype=float)
        ranked["similarity_score"] = sim_arr

        # Calibrate sparse TF-IDF cosine similarity relative to pool peak so top matches separate clearly
        max_sim = float(np.max(sim_arr)) if len(sim_arr) > 0 else 0.0
        if max_sim > 1e-6:
            denom = max(max_sim, 0.22)
            ranked["effective_similarity"] = np.clip(sim_arr / denom, 0.0, 1.0)
        else:
            ranked["effective_similarity"] = 0.0

        ranked["genre_match_score"] = ranked["parsed_genres"].apply(
            lambda x: self.calculate_genre_match_score(x, requested_genres)
        )

        ranked["recommendation_score"] = (
            self.w_genre * ranked["genre_match_score"]
            + self.w_rating * ranked["normalized_vote"]
            + self.w_popularity * ranked["normalized_popularity"]
            + self.w_similarity * ranked["effective_similarity"]
        )

        ranked["confidence_score"] = (ranked["recommendation_score"] * 100).clip(0, 100).round(1)

        if sort_by == "rating":
            ranked = ranked.sort_values(
                by=["vote_average", "weighted_rating", "recommendation_score"],
                ascending=[False, False, False],
            )
        elif sort_by == "popularity":
            ranked = ranked.sort_values(
                by=["popularity", "recommendation_score"],
                ascending=[False, False],
            )
        elif sort_by == "newest":
            ranked = ranked.sort_values(
                by=["release_year", "recommendation_score"],
                ascending=[False, False],
            )
        else:
            ranked = ranked.sort_values(by="recommendation_score", ascending=False)

        return ranked.head(top_n)
