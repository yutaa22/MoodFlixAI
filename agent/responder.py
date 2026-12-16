"""LLM Responder module for MoodFlix AI.

Generates an executive summary and movie-specific explanations connecting each
recommendation to the user's mood and intent, with a warm local template fallback.
"""

import json
import logging
from typing import Any, Dict, List, Optional
import pandas as pd

from .llm_client import OpenRouterJSONClient
from .prompts import RESPONDER_SYSTEM_PROMPT, RESPONDER_USER_TEMPLATE

logger = logging.getLogger(__name__)


class MovieResponder:
    """Uses OpenRouter LLM or local templates to explain recommendation choices."""

    def __init__(self, llm_client: Optional[OpenRouterJSONClient] = None) -> None:
        self.llm = llm_client or OpenRouterJSONClient()
        if not self.llm.is_available:
            logger.warning(
                "No OpenRouter API key detected. LLM Responder will use local template explanations."
            )

    def _heuristic_respond(
        self,
        user_query: str,
        planner_intent: str,
        movies: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate natural, metadata-aware explanations when LLM is unavailable."""
        logger.info("Executing local heuristic explanation generator...")

        overall_summary = (
            f"Curated around your request — \"{user_query}\" — these films align with your goal to "
            f"{planner_intent}. Each selection balances thematic relevance, audience acclaim, and genre tone."
        )

        explanations: Dict[str, str] = {}
        for movie in movies:
            title = str(movie.get("title", "Unknown Movie"))
            genres = movie.get("parsed_genres", [])
            genre_str = ", ".join(genres[:3]) if isinstance(genres, list) and genres else "its genre blend"
            rating = float(movie.get("vote_average", 0.0) or 0.0)
            director = str(movie.get("director", "") or "").strip()
            cast = movie.get("parsed_cast", [])
            lead_cast = ", ".join(cast[:2]) if isinstance(cast, list) and cast else ""
            similarity = float(movie.get("similarity_score", 0.0) or 0.0)
            genre_score = float(movie.get("genre_match_score", 0.0) or 0.0)

            clauses: List[str] = []
            if genre_score >= 0.5:
                clauses.append(f"its {genre_str} sensibility matches the atmosphere you're seeking")
            if similarity >= 0.08:
                clauses.append("its narrative themes directly echo the mood and keywords in your prompt")
            if rating >= 7.5:
                clauses.append(f"it carries strong critical and audience acclaim ({rating:.1f}/10)")
            elif rating >= 6.5:
                clauses.append(f"it delivers reliable crowd-pleasing craft ({rating:.1f}/10)")

            craft_bits: List[str] = []
            if director:
                craft_bits.append(f"directed by {director}")
            if lead_cast:
                craft_bits.append(f"featuring {lead_cast}")
            craft_note = f" ({', '.join(craft_bits)})" if craft_bits else ""

            if clauses:
                if len(clauses) > 1:
                    joined = f"{', '.join(clauses[:-1])}, and {clauses[-1]}"
                else:
                    joined = clauses[0]
                text = f"Selected{craft_note} because {joined}."
            else:
                text = f"Recommended{craft_note} as a strong {genre_str} fit for your viewing mood."

            explanations[title] = text

        return {
            "overall_summary": overall_summary,
            "explanations": explanations,
            "source": "heuristic",
            "model_used": "Local Editorial Engine",
        }

    def generate_explanations(
        self,
        user_query: str,
        planner_intent: str,
        movies_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Generate overall summary and tailored explanations for recommended movies."""
        if movies_df.empty:
            return {
                "overall_summary": "No titles matched that exact filter combination. Try loosening the rating or genre constraints.",
                "explanations": {},
                "source": "heuristic",
                "model_used": "Local Editorial Engine",
            }

        movies = movies_df.to_dict(orient="records")
        if not self.llm.is_available:
            return self._heuristic_respond(user_query, planner_intent, movies)

        try:
            movies_context = []
            for m in movies:
                overview = str(m.get("overview") or "")
                if len(overview) > 260:
                    overview = overview[:257].rstrip() + "..."
                movies_context.append(
                    {
                        "title": m.get("title"),
                        "release_year": m.get("release_year"),
                        "genres": m.get("parsed_genres", []),
                        "director": m.get("director", ""),
                        "cast": (m.get("parsed_cast") or [])[:3],
                        "vote_average": m.get("vote_average"),
                        "overview": overview,
                    }
                )

            user_prompt = RESPONDER_USER_TEMPLATE.format(
                user_query=user_query,
                planner_intent=planner_intent,
                movies_data=json.dumps(movies_context, indent=2),
            )

            parsed_response, used_model = self.llm.complete_json(
                system_prompt=RESPONDER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.35,
                max_tokens=2200,
            )

            raw_explanations = parsed_response.get("explanations", {})
            if not isinstance(raw_explanations, dict):
                raw_explanations = {}

            overall_summary = str(parsed_response.get("overall_summary") or "").strip()
            if not overall_summary:
                overall_summary = self._heuristic_respond(user_query, planner_intent, movies)["overall_summary"]

            return {
                "overall_summary": overall_summary,
                "explanations": raw_explanations,
                "source": "openrouter",
                "model_used": used_model,
            }

        except Exception as exc:
            logger.warning("OpenRouter Responder unavailable (%s). Falling back to templates.", exc)
            return self._heuristic_respond(user_query, planner_intent, movies)
