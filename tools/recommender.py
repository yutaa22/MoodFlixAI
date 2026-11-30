"""Recommender tool module for MoodFlix AI.

This module provides a unified tool interface for the AI Agent
to run movie searches.

It wraps the Analytics Engine and TMDB API Client to:
- Generate recommendations
- Enrich recommendations with runtime
- Provide trailer links
- Provide additional TMDB metadata

Poster functionality has intentionally been removed.
"""

import logging
from typing import Dict, Any, Optional

import pandas as pd

from analytics.analytics_engine import AnalyticsEngine
from .tmdb_api import TMDBApiClient


logger = logging.getLogger(__name__)


class RecommenderTool:
    """Unified recommendation tool invoked by the AI Agent."""

    def __init__(
        self,
        analytics_engine: AnalyticsEngine,
        tmdb_client: TMDBApiClient
    ) -> None:

        self.engine = analytics_engine
        self.tmdb_client = tmdb_client


    def execute_recommendation(
        self,
        planner_output: Dict[str, Any]
    ) -> pd.DataFrame:
        """Perform movie filtering, ranking and TMDB enrichment.

        Args:
            planner_output:
                {
                    "mood": str,
                    "intent": str,
                    "genres": List[str],
                    "language": str,
                    "minimum_rating": float,
                    "reason": str
                }

        Returns:
            DataFrame containing the recommended movies.
        """

        logger.info(
            "Executing recommendation request from Agent..."
        )


        # =================================================
        # EXTRACT PLANNER PARAMETERS
        # =================================================

        mood_query = planner_output.get(
            "mood",
            ""
        )

        intent_query = planner_output.get(
            "intent",
            ""
        )

        genres = planner_output.get(
            "genres",
            []
        )

        language = planner_output.get(
            "language",
            ""
        )

        try:

            min_rating = float(
                planner_output.get(
                    "minimum_rating",
                    0.0
                )
            )

        except Exception:

            min_rating = 0.0


        # =================================================
        # BUILD SEARCH QUERY
        # =================================================

        search_query = (
            f"{mood_query} "
            f"{intent_query}"
        ).strip()


        if not search_query:

            search_query = (
                "lighthearted entertaining "
                "family drama comedy action"
            )


        logger.info(
            f"Recommendation query: {search_query}"
        )


        # =================================================
        # ANALYTICS ENGINE
        # =================================================

        try:

            raw_recommendations = (
                self.engine.recommend(
                    query=search_query,
                    genres=genres,
                    language=language,
                    min_rating=min_rating,
                    top_n=10
                )
            )

        except Exception as e:

            logger.exception(
                "Analytics recommendation failed"
            )

            return pd.DataFrame()


        if (
            raw_recommendations is None
            or raw_recommendations.empty
        ):

            logger.warning(
                "No recommendations generated "
                "by Analytics Engine."
            )

            return pd.DataFrame()


        # =================================================
        # TMDB ENRICHMENT
        # =================================================

        enriched_rows = []


        for _, row in (
            raw_recommendations.iterrows()
        ):

            title = str(
                row.get(
                    "title",
                    ""
                )
            ).strip()


            if not title:

                continue


            # ---------------------------------------------
            # RELEASE YEAR
            # ---------------------------------------------

            release_date = row.get(
                "release_date"
            )

            release_year: Optional[str] = None


            if (
                pd.notna(release_date)
                and isinstance(
                    release_date,
                    str
                )
                and "-"
                in release_date
            ):

                release_year = (
                    release_date
                    .split("-")[0]
                )


            # ---------------------------------------------
            # TMDB METADATA
            # ---------------------------------------------

            try:

                tmdb_details = (
                    self.tmdb_client
                    .fetch_movie_metadata(
                        title,
                        release_year=release_year
                    )
                )

            except Exception as e:

                logger.warning(
                    f"TMDB enrichment failed "
                    f"for '{title}': {e}"
                )

                tmdb_details = {
                    "trailer_url": "",
                    "runtime": None,
                    "backdrop_url": "",
                    "api_source": "error"
                }


            # ---------------------------------------------
            # CREATE ENRICHED ROW
            # ---------------------------------------------

            row_dict = row.to_dict()


            # NO poster_url here.
            # Poster functionality removed completely.


            row_dict["trailer_url"] = (
                tmdb_details.get(
                    "trailer_url",
                    ""
                )
            )


            row_dict["backdrop_url"] = (
                tmdb_details.get(
                    "backdrop_url",
                    ""
                )
            )


            # ---------------------------------------------
            # RUNTIME
            # ---------------------------------------------

            tmdb_runtime = tmdb_details.get(
                "runtime"
            )

            dataset_runtime = row.get(
                "runtime",
                0
            )


            if (
                tmdb_runtime
                and pd.notna(tmdb_runtime)
            ):

                row_dict[
                    "runtime_minutes"
                ] = tmdb_runtime

            else:

                row_dict[
                    "runtime_minutes"
                ] = dataset_runtime


            # ---------------------------------------------
            # RELEASE YEAR
            # ---------------------------------------------

            row_dict[
                "release_year"
            ] = (
                release_year
                if release_year
                else "N/A"
            )


            enriched_rows.append(
                row_dict
            )


        # =================================================
        # FINAL DATAFRAME
        # =================================================

        if not enriched_rows:

            return pd.DataFrame()


        enriched_df = pd.DataFrame(
            enriched_rows
        )


        logger.info(
            "Successfully generated and enriched "
            f"{enriched_df.shape[0]} recommendations."
        )


        return enriched_df