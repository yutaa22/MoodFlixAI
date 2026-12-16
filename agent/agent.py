"""AI Agent Coordination module for MoodFlix AI.

Orchestrates the agentic recommendation loop:
Perceive (query) -> Plan (MoviePlanner) -> Execute Tool (RecommenderTool) ->
Observe Results -> Respond (MovieResponder).
Also supports movie-to-movie similarity discovery ("Find Similar").
"""

import logging
import re
from typing import Any, Dict, Optional
import pandas as pd

from .llm_client import OpenRouterJSONClient
from .planner import MoviePlanner
from .responder import MovieResponder
from tools.recommender import RecommenderTool

logger = logging.getLogger(__name__)


def _normalize_title_key(title: str) -> str:
    """Normalize a movie title for resilient dictionary key matching."""
    cleaned = re.sub(r"\s*\(\d{4}\)\s*$", "", str(title).strip())
    return re.sub(r"[^a-z0-9]+", "", cleaned.lower())


class MoodFlixAgent:
    """Central orchestrator representing the MoodFlix Tool-Using AI Agent."""

    def __init__(self, recommender_tool: RecommenderTool) -> None:
        self.recommender_tool = recommender_tool
        # Share one OpenRouter client so preferred/retired model state persists across calls
        shared_llm = OpenRouterJSONClient()
        self.planner = MoviePlanner(llm_client=shared_llm)
        self.responder = MovieResponder(llm_client=shared_llm)

    def _map_explanations(
        self,
        movies_df: pd.DataFrame,
        explanations_dict: Dict[str, Any],
        fallback_dict: Dict[str, str],
    ) -> pd.Series:
        """Map explanations onto recommendations using normalized title matching."""
        normalized_map = {
            _normalize_title_key(k): str(v).strip()
            for k, v in explanations_dict.items()
            if v and str(v).strip()
        }

        def lookup(title: str) -> str:
            if title in explanations_dict and str(explanations_dict[title]).strip():
                return str(explanations_dict[title]).strip()
            norm_key = _normalize_title_key(title)
            if norm_key in normalized_map:
                return normalized_map[norm_key]
            return fallback_dict.get(title, "Matches your selected mood, genre tone, and quality threshold.")

        return movies_df["title"].apply(lookup)

    def process_query(
        self,
        user_query: str,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run the full AI Agent recommendation pipeline for a natural-language query."""
        logger.info("Agent perceived new request: '%s'", user_query)
        filters = filters or {}

        # Step 1 & 2: Reason & Plan
        plan_params = self.planner.plan(user_query)

        # Apply explicit user filter overrides transparently
        effective_plan = dict(plan_params)
        if filters.get("genres"):
            effective_plan["genres"] = list(filters["genres"])
        if filters.get("language"):
            effective_plan["language"] = str(filters["language"])
        if filters.get("min_rating") is not None and float(filters["min_rating"]) > 0:
            effective_plan["minimum_rating"] = float(filters["min_rating"])

        logger.info("Agent formulated search plan: %s", effective_plan)

        # Step 3 & 4: Execute Tool & Observe
        try:
            recommended_movies_df, search_meta = self.recommender_tool.execute_recommendation(
                effective_plan,
                user_query=user_query,
                filters=filters,
            )
        except Exception as exc:
            logger.exception("Recommender Tool failed: %s", exc)
            return {
                "query": user_query,
                "mode": "mood",
                "planner_params": effective_plan,
                "search_meta": {},
                "overall_summary": "I encountered an issue querying the film catalog. Please try again.",
                "responder_meta": {"source": "error", "model_used": "N/A"},
                "recommendations": pd.DataFrame(),
            }

        if recommended_movies_df.empty:
            return {
                "query": user_query,
                "mode": "mood",
                "planner_params": effective_plan,
                "search_meta": search_meta,
                "overall_summary": (
                    "No films matched that exact combination of rating, language, and runtime constraints. "
                    "Try lowering the minimum rating or widening the release window."
                ),
                "responder_meta": {"source": "heuristic", "model_used": "Local Editorial Engine"},
                "recommendations": pd.DataFrame(),
            }

        # Step 5: Generate personalized explanations
        explanation_data = self.responder.generate_explanations(
            user_query=user_query,
            planner_intent=effective_plan.get("intent", "find matching movies"),
            movies_df=recommended_movies_df,
        )

        # Prepare fallback explanations so every movie always gets a rich justification
        fallback_data = self.responder._heuristic_respond(
            user_query=user_query,
            planner_intent=effective_plan.get("intent", "find matching movies"),
            movies=recommended_movies_df.to_dict(orient="records"),
        )

        recommended_movies_df = recommended_movies_df.copy()
        recommended_movies_df["why_recommended"] = self._map_explanations(
            recommended_movies_df,
            explanation_data.get("explanations", {}),
            fallback_data.get("explanations", {}),
        )

        return {
            "query": user_query,
            "mode": "mood",
            "planner_params": effective_plan,
            "search_meta": search_meta,
            "overall_summary": explanation_data.get("overall_summary", fallback_data["overall_summary"]),
            "responder_meta": {
                "source": explanation_data.get("source", "heuristic"),
                "model_used": explanation_data.get("model_used", "Local Editorial Engine"),
            },
            "recommendations": recommended_movies_df,
        }

    def find_similar_movies(
        self,
        movie_title: str,
        top_n: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Find films closest in content DNA (plot, themes, cast, director, genres) to a given title."""
        filters = filters or {}
        similar_df, seed_info = self.recommender_tool.execute_similar_search(
            movie_title=movie_title,
            top_n=top_n,
            filters=filters,
        )

        seed_genres = seed_info.get("genres", [])
        plan_params = {
            "mood": f"Inspired by {movie_title}",
            "intent": f"discover films sharing the tone, craft, and themes of {movie_title}",
            "genres": seed_genres[:3] or ["Drama"],
            "search_keywords": [movie_title] + seed_genres[:3],
            "language": filters.get("language", ""),
            "minimum_rating": float(filters.get("min_rating") or 0.0),
            "reason": f"Content-similarity vector search anchored on '{movie_title}' metadata DNA.",
            "source": "similarity",
            "model_used": "TF-IDF Cosine Similarity",
        }

        if similar_df.empty:
            return {
                "query": f"Similar to {movie_title}",
                "mode": "similar",
                "seed_movie": movie_title,
                "planner_params": plan_params,
                "search_meta": {"relaxed": False},
                "overall_summary": f"Could not find close matches for '{movie_title}' under the current filters.",
                "responder_meta": {"source": "similarity", "model_used": "TF-IDF Cosine Similarity"},
                "recommendations": pd.DataFrame(),
            }

        synthetic_query = f"Movies similar in tone, themes, and storytelling to {movie_title}"
        explanation_data = self.responder.generate_explanations(
            user_query=synthetic_query,
            planner_intent=plan_params["intent"],
            movies_df=similar_df,
        )
        fallback_data = self.responder._heuristic_respond(
            user_query=synthetic_query,
            planner_intent=plan_params["intent"],
            movies=similar_df.to_dict(orient="records"),
        )

        similar_df = similar_df.copy()
        similar_df["why_recommended"] = self._map_explanations(
            similar_df,
            explanation_data.get("explanations", {}),
            fallback_data.get("explanations", {}),
        )

        return {
            "query": f"Similar to {movie_title}",
            "mode": "similar",
            "seed_movie": movie_title,
            "planner_params": plan_params,
            "search_meta": {"relaxed": False},
            "overall_summary": explanation_data.get("overall_summary", fallback_data["overall_summary"]),
            "responder_meta": {
                "source": explanation_data.get("source", "heuristic"),
                "model_used": explanation_data.get("model_used", "Local Editorial Engine"),
            },
            "recommendations": similar_df,
        }
