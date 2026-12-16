"""Analytics Engine module for MoodFlix AI.

Coordinates data preprocessing, TF-IDF similarity search, multi-factor ranking,
movie-to-movie similarity, and unified dark-theme Plotly data visualizations.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .preprocessing import MoviePreprocessor
from .similarity import MovieSimilarityCalculator
from .ranking import MovieRanker

logger = logging.getLogger(__name__)

# Unified design tokens matching MoodFlix AI dark obsidian theme
CHART_PALETTE = [
    "#6366F1", "#818CF8", "#38BDF8", "#10B981",
    "#F59E0B", "#EC4899", "#A855F7", "#14B8A6",
]


def _style_plotly_fig(
    fig: go.Figure,
    title: str,
    height: int = 380,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
) -> go.Figure:
    """Apply consistent studio dark-mode styling to any Plotly figure."""
    layout_kwargs: Dict[str, Any] = {
        "title": {
            "text": title,
            "font": {"size": 15, "color": "#F1F5F9", "family": "Plus Jakarta Sans, Inter, sans-serif"},
            "x": 0.02,
            "xanchor": "left",
        },
        "paper_bgcolor": "rgba(14, 19, 31, 0.0)",
        "plot_bgcolor": "rgba(14, 19, 31, 0.0)",
        "font": {"color": "#94A3B8", "family": "Inter, sans-serif", "size": 12},
        "height": height,
        "margin": {"l": 20, "r": 20, "t": 54, "b": 24},
        "hoverlabel": {
            "bgcolor": "#0F172A",
            "bordercolor": "#6366F1",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    }
    if xaxis_title is not None:
        layout_kwargs["xaxis_title"] = xaxis_title
    if yaxis_title is not None:
        layout_kwargs["yaxis_title"] = yaxis_title

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.08)",
        zerolinecolor="rgba(148, 163, 184, 0.14)",
        tickfont={"color": "#94A3B8"},
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.08)",
        zerolinecolor="rgba(148, 163, 184, 0.14)",
        tickfont={"color": "#CBD5E1"},
    )
    return fig


class AnalyticsEngine:
    """Facade for preprocessing, similarity search, ranking, and analytics visualization."""

    def __init__(self) -> None:
        self.preprocessor = MoviePreprocessor()
        self.similarity_calculator = MovieSimilarityCalculator()
        self.ranker = MovieRanker()
        self.processed_df: Optional[pd.DataFrame] = None
        self._initialized = False

    def initialize(self, movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> None:
        """Merge, preprocess, and fit the TF-IDF vectorizer on the datasets."""
        logger.info("Initializing Analytics Engine...")
        merged_df = self.preprocessor.merge_datasets(movies_df, credits_df)
        self.processed_df = self.preprocessor.process(merged_df)
        self.similarity_calculator.fit(self.processed_df, text_column="soup")
        self._initialized = True
        logger.info("Analytics Engine initialized successfully.")

    def _ensure_ready(self) -> pd.DataFrame:
        if not self._initialized or self.processed_df is None:
            raise RuntimeError("Analytics Engine is not initialized. Call initialize() first.")
        return self.processed_df

    def recommend(
        self,
        query: str,
        genres: List[str],
        language: str = "",
        min_rating: float = 0.0,
        top_n: int = 10,
        genres_filter: Optional[List[str]] = None,
        year_range: Optional[Tuple[int, int]] = None,
        max_runtime: Optional[int] = None,
        sort_by: str = "match",
    ) -> pd.DataFrame:
        """Generate ranked movie recommendations matching specified parameters."""
        df = self._ensure_ready()

        filtered_df = self.ranker.filter_dataset(
            df,
            language=language,
            min_rating=min_rating,
            genres_filter=genres_filter,
            year_range=year_range,
            max_runtime=max_runtime,
            min_votes=10,
        )

        if filtered_df.empty:
            return pd.DataFrame()

        similarity_scores = self.similarity_calculator.calculate_query_similarity(query)
        aligned_similarities = similarity_scores[filtered_df.index.tolist()]

        return self.ranker.rank_movies(
            df=filtered_df,
            similarity_scores=aligned_similarities,
            requested_genres=genres,
            top_n=top_n,
            sort_by=sort_by,
        )

    def recommend_similar_to_movie(
        self,
        movie_title: str,
        top_n: int = 10,
        language: str = "",
        min_rating: float = 0.0,
        year_range: Optional[Tuple[int, int]] = None,
        max_runtime: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Find top similar films using movie-to-movie TF-IDF cosine similarity."""
        df = self._ensure_ready()
        matches = df[df["title"].str.lower().str.strip() == movie_title.lower().strip()]
        if matches.empty:
            return pd.DataFrame(), {}

        target_idx = int(matches.index[0])
        seed_row = df.loc[target_idx]
        seed_genres = seed_row.get("parsed_genres", []) or []

        similarity_scores = self.similarity_calculator.calculate_movie_to_movie_similarity(target_idx)

        candidate_df = df.drop(index=[target_idx])
        filtered_df = self.ranker.filter_dataset(
            candidate_df,
            language=language,
            min_rating=min_rating,
            year_range=year_range,
            max_runtime=max_runtime,
            min_votes=25,
        )

        if filtered_df.empty:
            return pd.DataFrame(), {"genres": seed_genres}

        aligned_similarities = similarity_scores[filtered_df.index.tolist()]
        ranked = self.ranker.rank_movies(
            df=filtered_df,
            similarity_scores=aligned_similarities,
            requested_genres=seed_genres,
            top_n=top_n,
            sort_by="match",
        )
        return ranked, {
            "title": seed_row["title"],
            "genres": seed_genres,
            "release_year": int(seed_row.get("release_year", 0) or 0),
        }

    def get_featured_movies(self, n: int = 8) -> pd.DataFrame:
        """Return diverse, acclaimed films from the dataset for the landing showcase."""
        df = self._ensure_ready()
        pool = df[(df["vote_count"] >= 1500) & (df["vote_average"] >= 7.5)].copy()
        if pool.empty:
            pool = df.sort_values(by="weighted_rating", ascending=False).head(40).copy()
        else:
            pool = pool.sort_values(by=["weighted_rating", "popularity"], ascending=False)

        # Pick diverse primary genres so the landing gallery spans moods
        selected_indices: List[int] = []
        seen_genres: set[str] = set()
        for idx, row in pool.iterrows():
            pg = row.get("primary_genre", "Other")
            if pg not in seen_genres:
                selected_indices.append(int(idx))
                seen_genres.add(pg)
            if len(selected_indices) >= n:
                break

        if len(selected_indices) < n:
            for idx in pool.index:
                if int(idx) not in selected_indices:
                    selected_indices.append(int(idx))
                if len(selected_indices) >= n:
                    break

        return df.loc[selected_indices].copy()

    def get_all_genres(self) -> List[str]:
        """Return sorted unique genres present in the dataset."""
        df = self._ensure_ready()
        return sorted({g for gl in df["parsed_genres"] for g in (gl or [])})

    def get_year_bounds(self) -> Tuple[int, int]:
        """Return (min_year, max_year) for valid release years in the dataset."""
        df = self._ensure_ready()
        valid = df.loc[df["release_year"] > 1900, "release_year"]
        if valid.empty:
            return 1920, 2017
        return int(valid.min()), int(valid.max())

    def get_top_languages(self, limit: int = 12) -> List[str]:
        """Return most common original language codes in the catalog."""
        df = self._ensure_ready()
        return df["original_language"].value_counts().head(limit).index.tolist()

    def get_summary_metrics(self, subset_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Calculate descriptive analytics summary metrics."""
        if self.processed_df is None:
            return {}
        df = subset_df if subset_df is not None else self.processed_df
        if df.empty:
            return {
                "total_movies": 0,
                "genres_count": 0,
                "average_rating": 0.0,
                "average_runtime": 0,
                "unique_languages": 0,
                "total_votes": 0,
                "year_min": 0,
                "year_max": 0,
            }

        unique_genres = {g for gl in df["parsed_genres"] for g in (gl or [])}
        valid_rt = df.loc[df["runtime"] > 0, "runtime"]
        avg_runtime = float(valid_rt.mean()) if not valid_rt.empty else 0.0
        valid_ratings = df.loc[df["vote_count"] > 0, "vote_average"]
        avg_rating = float(valid_ratings.mean()) if not valid_ratings.empty else float(df["vote_average"].mean())
        valid_years = df.loc[df["release_year"] > 1900, "release_year"]

        return {
            "total_movies": int(df.shape[0]),
            "genres_count": len(unique_genres),
            "average_rating": round(avg_rating, 2),
            "average_runtime": int(round(avg_runtime)),
            "unique_languages": int(df["original_language"].nunique()),
            "total_votes": int(df["vote_count"].sum()),
            "year_min": int(valid_years.min()) if not valid_years.empty else 0,
            "year_max": int(valid_years.max()) if not valid_years.empty else 0,
        }

    # ==========================================
    # UNIFIED DARK-THEME PLOTLY VISUALIZATIONS
    # ==========================================

    def plot_genre_distribution(self, subset_df: Optional[pd.DataFrame] = None) -> go.Figure:
        """Plot top genres by title volume, color-encoded by mean audience rating."""
        df = subset_df if subset_df is not None else self.processed_df
        if df is None or df.empty:
            return _style_plotly_fig(go.Figure(), "Genre Distribution")

        exploded = df[["parsed_genres", "vote_average"]].explode("parsed_genres").dropna(subset=["parsed_genres"])
        grouped = (
            exploded.groupby("parsed_genres", as_index=False)
            .agg(Count=("parsed_genres", "count"), AvgRating=("vote_average", "mean"))
            .sort_values("Count", ascending=False)
            .head(15)
        )
        grouped["AvgRating"] = grouped["AvgRating"].round(2)

        fig = px.bar(
            grouped,
            x="Count",
            y="parsed_genres",
            orientation="h",
            color="AvgRating",
            color_continuous_scale=[[0.0, "#312E81"], [0.5, "#6366F1"], [1.0, "#F59E0B"]],
            hover_data={"Count": ":,", "AvgRating": ":.2f", "parsed_genres": False},
            labels={"parsed_genres": "Genre", "AvgRating": "Avg Rating"},
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_colorbar={"title": "Rating"})
        return _style_plotly_fig(fig, "Genre Volume & Average Quality", height=400, xaxis_title="Film Count", yaxis_title="")

    def plot_rating_distribution(self, subset_df: Optional[pd.DataFrame] = None) -> go.Figure:
        """Plot distribution of ratings with a mean reference marker."""
        df = subset_df if subset_df is not None else self.processed_df
        if df is None or df.empty:
            return _style_plotly_fig(go.Figure(), "Rating Distribution")

        rated = df[df["vote_count"] > 0]
        mean_val = float(rated["vote_average"].mean()) if not rated.empty else 6.0

        fig = px.histogram(
            rated,
            x="vote_average",
            nbins=28,
            color_discrete_sequence=["#6366F1"],
            labels={"vote_average": "TMDB Rating"},
        )
        fig.update_traces(marker_line_color="rgba(199, 210, 254, 0.3)", marker_line_width=1)
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text=f"Mean {mean_val:.2f}",
            annotation_font_color="#FCD34D",
        )
        fig.update_layout(bargap=0.06)
        return _style_plotly_fig(fig, "Audience Rating Distribution", height=360, xaxis_title="Rating (out of 10)", yaxis_title="Films")

    def plot_popularity_distribution(self, subset_df: Optional[pd.DataFrame] = None) -> go.Figure:
        """Plot clipped popularity distribution safely using a DataFrame."""
        df = subset_df if subset_df is not None else self.processed_df
        if df is None or df.empty:
            return _style_plotly_fig(go.Figure(), "Popularity Distribution")

        pop_df = pd.DataFrame({"popularity": df["popularity"].clip(upper=150)})
        fig = px.histogram(
            pop_df,
            x="popularity",
            nbins=30,
            color_discrete_sequence=["#38BDF8"],
            labels={"popularity": "TMDB Popularity Score"},
        )
        fig.update_traces(marker_line_color="rgba(186, 230, 253, 0.25)", marker_line_width=1)
        fig.update_layout(bargap=0.06)
        return _style_plotly_fig(fig, "Popularity Distribution (Clipped at 150)", height=360, xaxis_title="Popularity Score", yaxis_title="Films")

    def plot_language_distribution(
        self,
        subset_df: Optional[pd.DataFrame] = None,
        include_english: bool = True,
    ) -> go.Figure:
        """Plot top original languages share as a sleek donut chart."""
        df = subset_df if subset_df is not None else self.processed_df
        if df is None or df.empty:
            return _style_plotly_fig(go.Figure(), "Language Distribution")

        lang_df = df if include_english else df[df["original_language"] != "en"]
        if lang_df.empty:
            return _style_plotly_fig(go.Figure(), "Language Share (No non-English titles in filter)")

        lang_counts = lang_df["original_language"].value_counts().head(8).reset_index()
        lang_counts.columns = ["Language", "Count"]
        lang_counts["Language"] = lang_counts["Language"].str.upper()

        fig = px.pie(
            lang_counts,
            values="Count",
            names="Language",
            color_discrete_sequence=CHART_PALETTE,
            hole=0.52,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label", textfont_size=11)
        title = "Catalog Language Share (Top 8)" if include_english else "International Language Share (Excl. EN)"
        return _style_plotly_fig(fig, title, height=400)

    def plot_decade_trends(self, subset_df: Optional[pd.DataFrame] = None) -> go.Figure:
        """Plot release volume and average rating trend across decades."""
        df = subset_df if subset_df is not None else self.processed_df
        if df is None or df.empty:
            return _style_plotly_fig(go.Figure(), "Catalog Timeline")

        valid = df[(df["release_year"] >= 1930) & (df["vote_count"] > 0)].copy()
        if valid.empty:
            return _style_plotly_fig(go.Figure(), "Catalog Timeline")

        valid["Decade"] = (valid["release_year"] // 10) * 10
        grouped = (
            valid.groupby("Decade", as_index=False)
            .agg(Films=("title", "count"), AvgRating=("vote_average", "mean"))
            .sort_values("Decade")
        )
        grouped["DecadeLabel"] = grouped["Decade"].astype(str) + "s"

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=grouped["DecadeLabel"],
                y=grouped["Films"],
                name="Films Released",
                marker_color="rgba(99, 102, 241, 0.72)",
                yaxis="y",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=grouped["DecadeLabel"],
                y=grouped["AvgRating"].round(2),
                name="Mean Rating",
                mode="lines+markers",
                line={"color": "#F59E0B", "width": 3},
                marker={"size": 7, "color": "#FBBF24"},
                yaxis="y2",
            )
        )
        fig.update_layout(
            yaxis={"title": "Films Released", "side": "left"},
            yaxis2={
                "title": "Mean Rating",
                "overlaying": "y",
                "side": "right",
                "range": [5.0, 8.5],
                "showgrid": False,
                "tickfont": {"color": "#FBBF24"},
            },
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 1, "xanchor": "right"},
        )
        return _style_plotly_fig(fig, "Cinema Volume & Mean Rating by Decade", height=370)

    def plot_rating_vs_popularity(self, subset_df: Optional[pd.DataFrame] = None) -> go.Figure:
        """Interactive scatter comparing Rating vs Popularity across primary genres."""
        df = subset_df if subset_df is not None else self.processed_df
        if df is None or df.empty:
            return _style_plotly_fig(go.Figure(), "Rating vs. Popularity")

        sample = df[df["vote_count"] >= 20].copy()
        if sample.shape[0] > 900:
            sample = sample.sort_values("popularity", ascending=False).head(900)

        top_genres = sample["primary_genre"].value_counts().head(7).index.tolist()
        sample["GenreGroup"] = sample["primary_genre"].where(sample["primary_genre"].isin(top_genres), "Other")
        sample["PopularityClipped"] = sample["popularity"].clip(upper=200)

        fig = px.scatter(
            sample,
            x="vote_average",
            y="PopularityClipped",
            color="GenreGroup",
            size="vote_count",
            size_max=22,
            hover_name="title",
            hover_data={"release_year": True, "vote_average": ":.1f", "popularity": ":.1f", "vote_count": ":,", "PopularityClipped": False, "GenreGroup": False},
            color_discrete_sequence=CHART_PALETTE,
            opacity=0.78,
        )
        fig.update_layout(legend={"title": "Primary Genre", "orientation": "v"})
        return _style_plotly_fig(
            fig,
            "Rating vs. Popularity Matrix (Top 900 Films)",
            height=410,
            xaxis_title="TMDB Rating",
            yaxis_title="Popularity (Clipped 200)",
        )

    def get_top_directors(self, subset_df: Optional[pd.DataFrame] = None, limit: int = 10) -> pd.DataFrame:
        """Aggregate directors with at least 3 films by mean weighted rating."""
        df = subset_df if subset_df is not None else self.processed_df
        if df is None or df.empty:
            return pd.DataFrame()

        valid = df[(df["director"].str.len() > 0) & (df["vote_count"] >= 50)]
        if valid.empty:
            return pd.DataFrame()

        grouped = (
            valid.groupby("director", as_index=False)
            .agg(
                Films=("title", "count"),
                AvgRating=("vote_average", "mean"),
                TotalVotes=("vote_count", "sum"),
                TopFilm=("title", "first"),
            )
        )
        grouped = grouped[grouped["Films"] >= 3].sort_values(
            by=["AvgRating", "TotalVotes"], ascending=False
        ).head(limit)
        grouped["AvgRating"] = grouped["AvgRating"].round(2)
        return grouped.rename(columns={"director": "Director", "AvgRating": "Avg Rating", "TotalVotes": "Total Votes", "TopFilm": "Notable Title"})

    def plot_recommendation_comparison(self, ranked_df: pd.DataFrame) -> go.Figure:
        """Plot stacked weighted scoring components for the current recommendation slate."""
        if ranked_df is None or ranked_df.empty:
            return _style_plotly_fig(go.Figure(), "Recommendation Score Composition")

        df_plot = ranked_df.head(10).iloc[::-1].copy()
        sim_col = "effective_similarity" if "effective_similarity" in df_plot.columns else "similarity_score"

        fig = go.Figure()
        components = [
            (sim_col, self.ranker.w_similarity, "Semantic Similarity", "#6366F1"),
            ("genre_match_score", self.ranker.w_genre, "Genre Alignment", "#10B981"),
            ("normalized_vote", self.ranker.w_rating, "Bayesian Rating", "#F59E0B"),
            ("normalized_popularity", self.ranker.w_popularity, "Log-Popularity", "#38BDF8"),
        ]
        for col, weight, label, color in components:
            vals = (df_plot[col].astype(float) * weight * 100).round(2)
            fig.add_trace(
                go.Bar(
                    y=df_plot["title"],
                    x=vals,
                    name=label,
                    orientation="h",
                    marker_color=color,
                    hovertemplate="%{y}<br>" + label + ": +%{x:.1f} pts<extra></extra>",
                )
            )

        fig.update_layout(
            barmode="stack",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        )
        return _style_plotly_fig(
            fig,
            "Recommendation Confidence Breakdown (100-pt Weighted Scale)",
            height=max(360, 44 * len(df_plot) + 90),
            xaxis_title="Weighted Points (0–100)",
            yaxis_title="",
        )
