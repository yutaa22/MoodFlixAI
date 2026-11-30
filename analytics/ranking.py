"""Movie ranking and scoring module for MoodFlix AI.

This module computes weighted recommendation scores combining content similarity,
genre match, popularity, and ratings. It also handles hard-filtering rules.
"""

import logging
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class MovieRanker:
    """Computes recommendation scores and ranks movies based on criteria."""

    def __init__(
        self,
        weight_genre: float = 0.30,
        weight_rating: float = 0.25,
        weight_popularity: float = 0.15,
        weight_similarity: float = 0.30
    ) -> None:
        """Initializes the ranker with weights for each component.

        The sum of weights should ideally be 1.0.

        Args:
            weight_genre: Weight for genre matches.
            weight_rating: Weight for user rating (vote average).
            weight_popularity: Weight for movie popularity.
            weight_similarity: Weight for text similarity score.
        """
        self.w_genre = weight_genre
        self.w_rating = weight_rating
        self.w_popularity = weight_popularity
        self.w_similarity = weight_similarity
        
        # Verify weights sum roughly to 1.0
        total = self.w_genre + self.w_rating + self.w_popularity + self.w_similarity
        if not np.isclose(total, 1.0):
            logger.warning(f"Recommendation score weights do not sum to 1.0 (Sum = {total}).")

    def calculate_genre_match_score(
        self,
        movie_genres: List[str],
        requested_genres: List[str]
    ) -> float:
        """Calculates a soft match score between movie genres and user request.

        Args:
            movie_genres: The genres associated with the movie.
            requested_genres: The genres requested by the user/planner.

        Returns:
            A score between 0.0 and 1.0 representing the proportion of matching genres.
        """
        if not requested_genres:
            return 1.0  # No genre preference means all movies get max genre score
            
        # Clean both lists for comparison
        req_clean = {g.strip().lower() for g in requested_genres}
        mov_clean = {g.strip().lower() for g in movie_genres}
        
        matches = req_clean.intersection(mov_clean)
        return len(matches) / len(req_clean)

    def filter_dataset(
        self,
        df: pd.DataFrame,
        language: Optional[str] = None,
        min_rating: Optional[float] = None
    ) -> pd.DataFrame:
        """Applies hard filters (language, minimum rating) to the dataset.

        Args:
            df: The processed movie DataFrame.
            language: Two-character language code (e.g. 'en', 'fr') or language name.
            min_rating: Minimum acceptable IMDb / Vote Average rating.

        Returns:
            A filtered pandas DataFrame.
        """
        filtered_df = df.copy()
        
        # Filter by language if specified
        if language:
            lang_clean = language.strip().lower()
            if len(lang_clean) > 0:
                logger.info(f"Filtering dataset by language: {lang_clean}")
                
                # Check both original_language (code) and parsed_languages (list of language codes/names)
                # We do a flexible check
                def lang_match(row: pd.Series) -> bool:
                    orig_lang = str(row.get("original_language", "")).lower()
                    parsed_langs = [str(l).lower() for l in row.get("parsed_languages", [])]
                    
                    # Check match for code (e.g., 'en') or language lists
                    return (orig_lang == lang_clean) or (lang_clean in parsed_langs)

                filtered_df = filtered_df[filtered_df.apply(lang_match, axis=1)]
                
        # Filter by rating if specified
        if min_rating is not None and min_rating > 0:
            logger.info(f"Filtering dataset by minimum rating: {min_rating}")
            filtered_df = filtered_df[filtered_df["vote_average"] >= min_rating]
            
        logger.info(f"Dataset size after hard filters: {filtered_df.shape[0]} rows")
        return filtered_df

    def rank_movies(
        self,
        df: pd.DataFrame,
        similarity_scores: np.ndarray,
        requested_genres: List[str],
        top_n: int = 10
    ) -> pd.DataFrame:
        """Computes weighted recommendation score and ranks the top N movies.

        Args:
            df: Preprocessed (and filtered) DataFrame.
            similarity_scores: Numpy array containing text similarity scores for all rows in df.
            requested_genres: List of genres requested by the user.
            top_n: Number of recommendations to return.

        Returns:
            A DataFrame containing the top N ranked movies with scores and justifications.
        """
        if df.empty:
            logger.warning("Empty dataframe provided to ranker.")
            return df
            
        # Ensure similarity_scores aligns with the filtered dataframe index
        # When filtering, we keep indices, so we map alignment
        df = df.copy()
        
        # Map similarity scores to the filtered dataframe
        df["similarity_score"] = similarity_scores
        
        # 1. Compute Genre Match Score
        df["genre_match_score"] = df["parsed_genres"].apply(
            lambda x: self.calculate_genre_match_score(x, requested_genres)
        )
        
        # 2. Compute Weighted Recommendation Score
        # Formula: w_genre * genre_score + w_rating * normalized_rating + w_popularity * normalized_popularity + w_similarity * similarity_score
        df["recommendation_score"] = (
            self.w_genre * df["genre_match_score"] +
            self.w_rating * df["normalized_vote"] +
            self.w_popularity * df["normalized_popularity"] +
            self.w_similarity * df["similarity_score"]
        )
        
        # 3. Compute Recommendation Confidence Score (scaled to 100%)
        df["confidence_score"] = (df["recommendation_score"] * 100).clip(0, 100).round(1)
        
        # Sort by recommendation score descending
        ranked_df = df.sort_values(by="recommendation_score", ascending=False)
        
        # Return top N
        return ranked_df.head(top_n)
