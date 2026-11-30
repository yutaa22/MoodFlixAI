"""Analytics Engine module for MoodFlix AI.

This module coordinates data cleaning, text similarity computation,
recommendation ranking, and generates descriptive analytics and charts.
"""

import logging
from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from .preprocessing import MoviePreprocessor
from .similarity import MovieSimilarityCalculator
from .ranking import MovieRanker

logger = logging.getLogger(__name__)


class AnalyticsEngine:
    """Facade for preprocessing, similarity search, ranking, and analytics visualization."""

    def __init__(self) -> None:
        self.preprocessor = MoviePreprocessor()
        self.similarity_calculator = MovieSimilarityCalculator()
        self.ranker = MovieRanker()
        self.processed_df = None
        self._initialized = False

    def initialize(self, movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> None:
        """Merges, preprocesses, and fits the vectorizer on the movie datasets.

        Args:
            movies_df: Raw movies DataFrame.
            credits_df: Raw credits DataFrame.
        """
        logger.info("Initializing Analytics Engine...")
        
        # Merge datasets
        merged_df = self.preprocessor.merge_datasets(movies_df, credits_df)
        
        # Process datasets (JSON fields, normalization, text soup)
        self.processed_df = self.preprocessor.process(merged_df)
        
        # Fit similarity model
        self.similarity_calculator.fit(self.processed_df, text_column="soup")
        
        self._initialized = True
        logger.info("Analytics Engine initialized successfully.")

    def recommend(
        self,
        query: str,
        genres: List[str],
        language: str = "",
        min_rating: float = 0.0,
        top_n: int = 10
    ) -> pd.DataFrame:
        """Generates ranked movie recommendations matching specified parameters.

        Args:
            query: The natural language search query / mood text.
            genres: Recommended genre filter list.
            language: Filter language code (optional).
            min_rating: Minimum filter rating (optional).
            top_n: Number of recommendations to return.

        Returns:
            A ranked DataFrame of the top N recommended movies.
        """
        if not self._initialized or self.processed_df is None:
            raise RuntimeError("Analytics Engine is not initialized. Call initialize() first.")
            
        logger.info(f"Generating recommendations for query='{query}' (Genres={genres}, Lang={language}, MinRating={min_rating})")
        
        # 1. Hard filter the dataset
        filtered_df = self.ranker.filter_dataset(
            self.processed_df,
            language=language,
            min_rating=min_rating
        )
        
        if filtered_df.empty:
            logger.warning("No movies matched the hard filters.")
            return pd.DataFrame()
            
        # 2. Compute similarity scores for the entire dataset
        # To match query to the filtered dataframe properly, we calculate similarity scores
        # for ALL rows, then align it using the filtered dataframe's row indices.
        similarity_scores = self.similarity_calculator.calculate_query_similarity(query)
        
        # Filter the similarity scores array to match the filtered dataframe indices
        filtered_indices = filtered_df.index.tolist()
        aligned_similarities = similarity_scores[filtered_indices]
        
        # 3. Score and rank movies
        recommendations = self.ranker.rank_movies(
            df=filtered_df,
            similarity_scores=aligned_similarities,
            requested_genres=genres,
            top_n=top_n
        )
        
        return recommendations

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Calculates descriptive analytics summary metrics from the database.

        Returns:
            A dictionary containing key dataset indicators.
        """
        if self.processed_df is None:
            return {}
            
        df = self.processed_df
        
        # Explode parsed genres to count unique
        all_genres = []
        for g_list in df["parsed_genres"]:
            all_genres.extend(g_list)
        unique_genres = set(all_genres)
        
        # Average runtime (excluding 0)
        avg_runtime = df[df["runtime"] > 0]["runtime"].mean()
        avg_rating = df["vote_average"].mean()
        
        return {
            "total_movies": int(df.shape[0]),
            "genres_count": len(unique_genres),
            "average_rating": float(round(avg_rating, 2)),
            "average_runtime": int(round(avg_runtime)) if not pd.isna(avg_runtime) else 0,
            "unique_languages": int(df["original_language"].nunique())
        }

    # ==========================================
    # PLOTLY DATA VISUALIZATIONS FOR DASHBOARD
    # ==========================================

    def plot_genre_distribution(self) -> go.Figure:
        """Plots the overall genre distribution in the dataset."""
        if self.processed_df is None:
            return go.Figure()
            
        # Explode genres and count
        genres_series = self.processed_df["parsed_genres"].explode()
        genre_counts = genres_series.value_counts().reset_index()
        genre_counts.columns = ["Genre", "Count"]
        
        # Get top 15 genres for cleaner display
        genre_counts = genre_counts.head(15)
        
        fig = px.bar(
            genre_counts,
            x="Count",
            y="Genre",
            orientation="h",
            title="Genre Distribution in Database",
            color="Count",
            color_continuous_scale="Viridis",
            template="plotly_dark"
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        return fig

    def plot_rating_distribution(self) -> go.Figure:
        """Plots a histogram of movie ratings (vote average)."""
        if self.processed_df is None:
            return go.Figure()
            
        fig = px.histogram(
            self.processed_df[self.processed_df["vote_average"] > 0],
            x="vote_average",
            nbins=30,
            title="Movie Rating (Vote Average) Distribution",
            color_discrete_sequence=["#FF4B4B"],
            labels={"vote_average": "IMDb / TMDB Rating"},
            template="plotly_dark"
        )
        fig.update_layout(bargap=0.05)
        return fig

    def plot_popularity_distribution(self) -> go.Figure:
        """Plots a histogram of movie popularity scores."""
        if self.processed_df is None:
            return go.Figure()
            
        # Clip long tail for readability
        popularity_data = self.processed_df["popularity"].clip(upper=150)
        
        fig = px.histogram(
            popularity_data,
            x="popularity",
            nbins=30,
            title="Movie Popularity Score Distribution (Clipped at 150)",
            color_discrete_sequence=["#1F77B4"],
            labels={"popularity": "Popularity Score"},
            template="plotly_dark"
        )
        fig.update_layout(bargap=0.05)
        return fig

    def plot_language_distribution(self) -> go.Figure:
        """Plots a bar chart of the top 10 original languages."""
        if self.processed_df is None:
            return go.Figure()
            
        lang_counts = self.processed_df["original_language"].value_counts().reset_index()
        lang_counts.columns = ["Language Code", "Count"]
        
        # Top 8 languages
        top_langs = lang_counts.head(8)
        
        fig = px.pie(
            top_langs,
            values="Count",
            names="Language Code",
            title="Language Share in Movie Database (Top 8)",
            color_discrete_sequence=px.colors.sequential.Plasma,
            template="plotly_dark",
            hole=0.4
        )
        return fig

    def plot_recommendation_comparison(self, ranked_df: pd.DataFrame) -> go.Figure:
        """Plots a comparison of the top recommendations' final scores and component scores.

        Args:
            ranked_df: The top recommended movies.
        """
        if ranked_df.empty:
            return go.Figure()
            
        # Take up to 10 recommendations
        df_plot = ranked_df.head(10).copy()
        
        # Reverse rows so highest ranks appear at top in horizontal bar
        df_plot = df_plot.iloc[::-1]
        
        fig = go.Figure()
        
        # Add bars for different component scores
        fig.add_trace(go.Bar(
            y=df_plot["title"],
            x=df_plot["similarity_score"] * self.ranker.w_similarity,
            name="Text Similarity Contribution",
            orientation="h",
            marker_color="#1f77b4"
        ))
        
        fig.add_trace(go.Bar(
            y=df_plot["title"],
            x=df_plot["genre_match_score"] * self.ranker.w_genre,
            name="Genre Match Contribution",
            orientation="h",
            marker_color="#2ca02c"
        ))
        
        fig.add_trace(go.Bar(
            y=df_plot["title"],
            x=df_plot["normalized_vote"] * self.ranker.w_rating,
            name="Rating Contribution",
            orientation="h",
            marker_color="#d62728"
        ))
        
        fig.add_trace(go.Bar(
            y=df_plot["title"],
            x=df_plot["normalized_popularity"] * self.ranker.w_popularity,
            name="Popularity Contribution",
            orientation="h",
            marker_color="#ff7f0e"
        ))
        
        fig.update_layout(
            title="Recommendation Score Composition (Weighted)",
            barmode="stack",
            xaxis_title="Final Score",
            yaxis_title="Movie Title",
            template="plotly_dark",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        return fig
